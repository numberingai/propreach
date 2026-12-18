# Reproducing the paper's numbers

The paper's full tables, figures and stored per-prompt counts are distributed in the [supplementary material](https://openreview.net/forum?id=sExnSJkndM), which can be downloaded from the paper's OpenReview page.

## 1. Download and unpack the supplementary archive

Download the supplementary archive from the [paper's OpenReview page](https://openreview.net/forum?id=sExnSJkndM) and unpack it into a local directory:

```bash
unzip reproduction_small.zip -d paper_supplement
cd paper_supplement/reproduction
```

## 2. Rebuild the paper's derived tables and numbers (CPU only)

The archive includes every stored per-prompt and per-response summary array needed to recompute the paper's bootstrap estimates, tables and figures without re-running GPU inference:

```bash
bash run.sh
```

See `reproduction/README.md` inside the archive for the list of individual scripts (for example, `analysis/units/` for the per-response splits and `code_addendum/checkpoints/score_checkpoints.py` for Figure 1 and the 26 intermediate training checkpoints).

## 3. Verifying Figure 1 with `propreach`

This repository includes `examples/data/figure1_released_conn31.npz`, holding the stored per-prompt teacher-forced counts for Figure 1 (`Olmo-3-1025-7B` to `Olmo-3-7B-RL-Zero-Code`, 31 line-opening connectives, 600 model-written prompts, released format, first 384 tokens) extracted from `reproduction/code_addendum/data/checkpoints/stored/released_tf_*__natpop600.npz`. Run either the example script or the unit test:

```bash
python examples/figure1_from_paper.py
pytest tests/test_paper_reproduction.py
```

Both reproduce `c_B(B) = 1.022`, `c_B(T) = 1.380`, `c_T(T) = 1.224` per response and the printed 95% intervals `delta_gen = 0.20 [0.17, 0.24]`, `delta_prop = -0.16 [-0.17, -0.14]` and `delta_reach = 0.36 [0.32, 0.40]`.

## 4. Running fresh sampling and teacher forcing on GPUs

To regenerate responses and teacher-forced passes from the released Hugging Face checkpoints from scratch, inspect the generation scripts under `reproduction/generation/` and `reproduction/code_addendum/gpu/` inside the supplementary archive, or pass stored response JSONL files directly to `propreach split`.
