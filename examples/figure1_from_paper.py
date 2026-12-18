"""Reproduce Figure 1 of the paper from stored per-prompt teacher-forced counts.

Runs on CPU in seconds with no model download. Uses the stored per-prompt
counts for Olmo-3-1025-7B to Olmo-3-7B-RL-Zero-Code (31 line-opening
connectives, 600 model-written prompts, released format, first 384 tokens).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from propreach import compute_split

DATA_PATH = Path(__file__).resolve().parent / "data" / "figure1_released_conn31.npz"


def main() -> None:
    with np.load(DATA_PATH, allow_pickle=False) as data:
        result = compute_split(
            data["c_b_b"],
            data["c_b_t"],
            data["c_t_b"],
            data["c_t_t"],
            responses_per_prompt_b=data["responses_per_prompt_b"],
            responses_per_prompt_t=data["responses_per_prompt_t"],
            n_draws=2000,
            seed=20270118,
            stream=34300,
        )
    print(result.format_table())


if __name__ == "__main__":
    main()
