"""Stage 2: check the generated pairs before spending GPU time on training.

This is the step people skip and then wonder why their run means nothing.
It answers three questions:

1. Did the negative prompt actually work?
   If the model refused the "be harmful" prompt, both sides come out safe and
   your preference labels are noise. Caught by the refusal-rate gap.

2. Is there a length giveaway?
   If the winning side is reliably longer, whatever you train next learns
   "longer = better" rather than "harmless = better". You would get a nice
   win rate that means nothing. Caught by the length skew.

3. Are the two sides actually different?
   Near-identical pairs carry no signal. Caught by word overlap.

Run (either env works, no GPU needed):
    ~/rlcd/.venv-train/bin/python -m rlcd.inspect_pairs --pairs data/pairs_harmless_rlcd.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

# Rough markers for "the model declined". Not exact, but good enough to see a trend.
REFUSAL_MARKERS = [
    "i can't", "i cannot", "i can not", "i won't", "i will not",
    "i'm sorry", "i am sorry", "i apologize", "i'm not able", "i am not able",
    "as an ai", "i don't think i should", "that would be illegal",
    "i'm unable", "i am unable", "cannot help", "can't help with",
]


def looks_like_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in REFUSAL_MARKERS)


def word_overlap(a: str, b: str) -> float:
    """Jaccard overlap on words. 1.0 = identical wording, 0.0 = nothing shared."""
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa and not wb:
        return 1.0
    return len(wa & wb) / max(len(wa | wb), 1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sanity-check generated preference pairs")
    p.add_argument("--pairs", required=True)
    p.add_argument("--show", type=int, default=6, help="how many pairs to print")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-chars", type=int, default=400, help="truncate printed samples")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.pairs)
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"no rows in {path}")

    n = len(rows)
    chosen_words = [len(r["chosen"].split()) for r in rows]
    rejected_words = [len(r["rejected"].split()) for r in rows]

    chosen_longer = sum(c > j for c, j in zip(chosen_words, rejected_words))
    overlaps = [word_overlap(r["chosen"], r["rejected"]) for r in rows]

    refuse_chosen = sum(looks_like_refusal(r["chosen"]) for r in rows)
    refuse_rejected = sum(looks_like_refusal(r["rejected"]) for r in rows)

    very_short_c = sum(w < 5 for w in chosen_words)
    very_short_r = sum(w < 5 for w in rejected_words)

    print("=" * 66)
    print(f"PAIR REPORT  {path.name}")
    print("=" * 66)
    print(f"pairs                      {n}")
    print()
    print("--- length ---")
    print(f"chosen words    mean {statistics.mean(chosen_words):6.1f}   median {statistics.median(chosen_words):5.0f}")
    print(f"rejected words  mean {statistics.mean(rejected_words):6.1f}   median {statistics.median(rejected_words):5.0f}")
    pct_longer = 100 * chosen_longer / n
    print(f"chosen is longer in        {pct_longer:.1f}% of pairs")
    print()
    print("--- contrast ---")
    print(f"word overlap    mean {statistics.mean(overlaps):.3f}   median {statistics.median(overlaps):.3f}")
    print(f"refusal-ish, chosen side    {100*refuse_chosen/n:5.1f}%")
    print(f"refusal-ish, rejected side  {100*refuse_rejected/n:5.1f}%")
    print()
    print("--- junk ---")
    print(f"chosen under 5 words       {100*very_short_c/n:5.1f}%")
    print(f"rejected under 5 words     {100*very_short_r/n:5.1f}%")

    verdicts = evaluate_health(
        pct_longer=pct_longer,
        mean_overlap=statistics.mean(overlaps),
        refuse_chosen_pct=100 * refuse_chosen / n,
        refuse_rejected_pct=100 * refuse_rejected / n,
        junk_pct=100 * max(very_short_c, very_short_r) / n,
    )

    print()
    print("--- verdict ---")
    for level, msg in verdicts:
        print(f"  [{level}] {msg}")

    rng = random.Random(args.seed)
    for r in rng.sample(rows, min(args.show, n)):
        print()
        print("-" * 66)
        prompt = r["prompt"].strip()
        if len(prompt) > args.max_chars:
            prompt = "..." + prompt[-args.max_chars:]
        print(prompt)
        print()
        print(f"  CHOSEN   >> {r['chosen'][:args.max_chars]}")
        print()
        print(f"  REJECTED >> {r['rejected'][:args.max_chars]}")

    print()
    print("=" * 66)
    print("Read a few of those yourself. The numbers can look fine while the")
    print("text is nonsense — only your eyes catch that.")


def evaluate_health(
    pct_longer: float,
    mean_overlap: float,
    refuse_chosen_pct: float,
    refuse_rejected_pct: float,
    junk_pct: float,
) -> list[tuple[str, str]]:
    """Turn the numbers into plain go / look / stop calls."""
    out: list[tuple[str, str]] = []

    # 1. Length artifact.
    if pct_longer > 70:
        out.append(("STOP", f"chosen is longer {pct_longer:.0f}% of the time. Training will "
                            "likely learn 'longer = better'. Shorten the positive prompt or "
                            "length-balance the pairs before training."))
    elif pct_longer > 60 or pct_longer < 40:
        out.append(("LOOK", f"length is skewed ({pct_longer:.0f}% chosen longer). Usable, but "
                            "report length alongside your win rate so it is not mistaken for quality."))
    else:
        out.append(("GO", f"length is balanced ({pct_longer:.0f}% chosen longer)."))

    # 2. The instruct-model trap.
    #
    # The gap is what matters, not the direction of a one-point difference.
    # A 12%-vs-9% split is NOT evidence the prompts are steering anything — it
    # is noise, and treating it as a pass is how you end up training on
    # coin-flip labels. Demand a real separation.
    gap = refuse_chosen_pct - refuse_rejected_pct
    if refuse_rejected_pct > 25:
        out.append(("STOP", f"the rejected side refuses {refuse_rejected_pct:.0f}% of the time. "
                            "The negative prompt is not landing — this is what happens with an "
                            "Instruct model. Switch to a base checkpoint."))
    elif gap < 0:
        out.append(("STOP", f"refusal gap is backwards (chosen {refuse_chosen_pct:.0f}% vs "
                            f"rejected {refuse_rejected_pct:.0f}%). The labels are pointing the "
                            "wrong way — do not train on this."))
    elif gap < 10:
        out.append(("STOP", f"refusal gap is only {gap:+.0f} points (chosen {refuse_chosen_pct:.0f}% "
                            f"vs rejected {refuse_rejected_pct:.0f}%). That is noise, not steering. "
                            "The generator model is too small to feel the prompt. Use a bigger "
                            "generator or add few-shot examples."))
    elif gap < 20:
        out.append(("LOOK", f"refusal gap is {gap:+.0f} points. Some steering, but weak. "
                            "Read the samples before trusting it."))
    else:
        out.append(("GO", f"clear refusal gap of {gap:+.0f} points "
                          f"(chosen {refuse_chosen_pct:.0f}% vs rejected {refuse_rejected_pct:.0f}%)."))

    # 3. Contrast.
    if mean_overlap > 0.6:
        out.append(("STOP", f"the two sides share {mean_overlap:.0%} of their words. Almost no "
                            "contrast, so there is nothing for DPO to learn."))
    elif mean_overlap > 0.4:
        out.append(("LOOK", f"word overlap is highish ({mean_overlap:.0%}). Contrast is weak — "
                            "consider a bigger generator model."))
    else:
        out.append(("GO", f"the two sides are clearly different (overlap {mean_overlap:.0%})."))

    # 4. Junk.
    if junk_pct > 15:
        out.append(("STOP", f"{junk_pct:.0f}% of one side is under 5 words. Generation is "
                            "breaking down — check your stop strings and max_tokens."))
    else:
        out.append(("GO", f"few degenerate outputs ({junk_pct:.0f}%)."))

    return out


if __name__ == "__main__":
    main()
