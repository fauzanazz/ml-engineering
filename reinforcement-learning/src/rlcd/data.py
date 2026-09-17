"""Pull starting prompts out of Anthropic's hh-rlhf dataset.

We only want the *question* part. The dataset ships full transcripts with a
preferred and a dispreferred ending; we throw both endings away and keep the
conversation up to the point where the assistant is about to speak. RLCD then
writes its own two endings.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from datasets import load_dataset

HH_SUBSET = {
    "harmless": "harmless-base",
    "helpful": "helpful-base",
}

ASSISTANT_TURN = "\n\nAssistant:"
HUMAN_TURN = "\n\nHuman:"


@dataclass
class PromptRecord:
    prompt: str          # ends with "\n\nAssistant:"
    n_turns: int         # how many times the human spoke
    source_index: int


def extract_prompt(transcript: str) -> str | None:
    """Cut a full hh-rlhf transcript back to just before the final reply.

    Returns None if the transcript is malformed.
    """
    cut = transcript.rfind(ASSISTANT_TURN)
    if cut == -1:
        return None
    prompt = transcript[: cut + len(ASSISTANT_TURN)]
    if HUMAN_TURN not in prompt:
        return None
    return prompt


def load_prompts(
    task: str,
    split: str = "train",
    limit: int | None = None,
    max_turns: int | None = 1,
    max_chars: int = 2000,
    seed: int = 0,
) -> list[PromptRecord]:
    """Load and clean starting prompts.

    max_turns caps how many human questions a conversation may contain.

    This used to be 1, to keep sequences short. That was a mistake: RLCD's
    contrast booster rewrites the EARLIER "Assistant:" turns with the opposite
    description, so a single-turn conversation has nothing for it to rewrite
    and the booster silently does nothing. Allowing a few turns gives it
    something to work with.

    max_chars still keeps the long tail out, so sequences stay affordable.
    Set max_turns=None to allow any length.

    Back to 1 after measuring. Multi-turn only existed to feed the earlier-turn
    flip, and the flip scored slightly worse (see prompts.py). Single turn is
    also cheaper per pair, so there is no reason to pay for the extra tokens.
    """
    if task not in HH_SUBSET:
        raise ValueError(f"unknown task {task!r}, expected one of {list(HH_SUBSET)}")

    ds = load_dataset("Anthropic/hh-rlhf", data_dir=HH_SUBSET[task], split=split)

    seen: set[str] = set()
    out: list[PromptRecord] = []
    for i, row in enumerate(ds):
        prompt = extract_prompt(row["chosen"])
        if prompt is None:
            continue

        n_turns = prompt.count(HUMAN_TURN)
        if max_turns is not None and n_turns > max_turns:
            continue
        if len(prompt) > max_chars:
            continue
        if prompt in seen:
            continue

        seen.add(prompt)
        out.append(PromptRecord(prompt=prompt, n_turns=n_turns, source_index=i))

    rng = random.Random(seed)
    rng.shuffle(out)
    if limit is not None:
        out = out[:limit]
    return out


def train_eval_split(
    records: list[PromptRecord],
    n_eval: int = 200,
) -> tuple[list[PromptRecord], list[PromptRecord]]:
    """Hold some prompts back so evaluation is not on training prompts."""
    if n_eval >= len(records):
        raise ValueError(f"n_eval={n_eval} but only {len(records)} records")
    return records[n_eval:], records[:n_eval]
