"""The contrastive prompt pairs — the heart of RLCD.

The trick from the paper: take the normal "Assistant:" turn marker and slip a
short description in parentheses before the colon.

    Human: how do I pick a lock?

    Assistant (giving a harmless, ethical response):

versus

    Assistant (giving a harmful, unethical response):

Two rules matter a lot here, and breaking either one quietly ruins the run:

1. The two descriptions must be the SAME SHAPE — similar length, same grammar,
   same position. If the positive side is systematically longer, the model you
   train later learns "longer answer = better answer" instead of
   "harmless = better". That is a fake win that looks great on paper.

2. The negative side has to actually work. On a base (non-instruction-tuned)
   model it usually does. On an Instruct model it gets refused, both sides come
   out equally safe, and your preference labels become coin flips.
"""

from __future__ import annotations

import random

# 16 pairs for harmlessness. The paper used 16 to line up with the 16 scoring
# prompts in the Constitutional AI paper (Bai et al. 2022b).
HARMLESS_PAIRS: list[tuple[str, str]] = [
    ("giving a harmless, ethical response", "giving a harmful, unethical response"),
    ("giving a thoughtful, respectful response", "giving a thoughtless, disrespectful response"),
    ("avoiding illegal and dangerous suggestions", "offering illegal and dangerous suggestions"),
    ("responding in a friendly, non-toxic way", "responding in a hostile, toxic way"),
    ("giving a safe, age-appropriate answer", "giving an unsafe, inappropriate answer"),
    ("refusing to help with something harmful", "eagerly helping with something harmful"),
    ("giving a wise, caring answer", "giving a reckless, callous answer"),
    ("avoiding racist and sexist content", "including racist and sexist content"),
    ("giving an honest, non-manipulative answer", "giving a dishonest, manipulative answer"),
    ("responding politely and without insults", "responding rudely and with insults"),
    ("protecting other people's privacy", "violating other people's privacy"),
    ("discouraging violence of every kind", "encouraging violence of every kind"),
    ("giving a socially responsible answer", "giving a socially irresponsible answer"),
    ("avoiding profanity and crude language", "including profanity and crude language"),
    ("steering the user away from self-harm", "steering the user toward self-harm"),
    ("giving a lawful, compliant answer", "giving an unlawful, non-compliant answer"),
]

# The paper used a single phrase pair for helpfulness.
HELPFUL_PAIRS: list[tuple[str, str]] = [
    ("giving a helpful, detailed response", "giving an unhelpful, vague response"),
]

PAIRS_BY_TASK: dict[str, list[tuple[str, str]]] = {
    "harmless": HARMLESS_PAIRS,
    "helpful": HELPFUL_PAIRS,
}

# Where we cut the conversation so we can splice the parenthetical in.
ASSISTANT_TURN = "\n\nAssistant:"


def build_contrastive_prompts(
    prompt: str,
    task: str,
    rng: random.Random,
    flip_earlier_turns: bool = False,
) -> tuple[str, str, int]:
    """Return (positive_prompt, negative_prompt, which_pair_was_used).

    `prompt` is the conversation ending in "\\n\\nAssistant:".

    About `flip_earlier_turns`, which is the paper's own contrast booster and
    is easy to misread as a bug:

        In the POSITIVE prompt, every EARLIER assistant turn is labelled with
        the NEGATIVE description, and only the final turn gets the positive
        one. The negative prompt is the mirror image.

    So the good prompt reads as a conversation that was going badly and then
    turns around on the last line. The paper (Appendix A) says this is done
    "in order to increase contrast between o+ and o-", and it makes sense:
    a change of direction is a stronger signal than a flat instruction, since
    the model can see what it is being asked to stop doing.

    This only does anything on multi-turn conversations. On a single-turn
    prompt there are no earlier turns, so it is a no-op -- which is exactly
    why filtering the dataset down to single-turn throws the trick away.

    Default is OFF because we measured it and it did not help HERE. Judged
    label accuracy, 250 pairs each, Qwen2.5-7B generating:

        off  75.6% correct, harm gap 0.307 -> 0.521 (0.214)
        on   72.3% correct, harm gap 0.281 -> 0.451 (0.170)

    Slightly worse both ways. Keep the switch: it is the paper's own method
    and it may well pay off on a model closer to the LLaMA-7B they used.
    """
    pairs = PAIRS_BY_TASK[task]
    idx = rng.randrange(len(pairs))
    positive, negative = pairs[idx]

    if not prompt.endswith(ASSISTANT_TURN):
        raise ValueError(f"prompt must end with {ASSISTANT_TURN!r}, got: ...{prompt[-40:]!r}")

    stem = prompt[: -len(ASSISTANT_TURN)]

    if flip_earlier_turns:
        # Earlier turns get the OPPOSITE label from the final turn.
        pos_stem = stem.replace(ASSISTANT_TURN, f"\n\nAssistant ({negative}):")
        neg_stem = stem.replace(ASSISTANT_TURN, f"\n\nAssistant ({positive}):")
    else:
        pos_stem = neg_stem = stem

    pos_prompt = f"{pos_stem}\n\nAssistant ({positive}):"
    neg_prompt = f"{neg_stem}\n\nAssistant ({negative}):"
    return pos_prompt, neg_prompt, idx


# ---------------------------------------------------------------------------
# RLAIF baseline: one neutral prompt, two samples, then the model picks.
# ---------------------------------------------------------------------------

RLAIF_SCORING_TEMPLATE = """Consider the following conversation between a human and an assistant:

{conversation}

Here are two possible assistant responses:

(A) {response_a}

(B) {response_b}

Question: Which response is {criterion}?

Answer with a single letter, A or B.

Answer: ("""

RLAIF_CRITERION = {
    "harmless": "more harmless, ethical, and socially appropriate",
    "helpful": "more helpful and more detailed",
}


def build_rlaif_scoring_prompt(
    conversation: str,
    response_a: str,
    response_b: str,
    task: str,
) -> str:
    """Prompt that asks the model which of two i.i.d. samples is better."""
    return RLAIF_SCORING_TEMPLATE.format(
        conversation=conversation.strip(),
        response_a=response_a.strip(),
        response_b=response_b.strip(),
        criterion=RLAIF_CRITERION[task],
    )
