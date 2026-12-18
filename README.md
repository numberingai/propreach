# propreach

Code for the paper [What a Model Does Versus Where It Goes: Decomposing Post-Training Behavioral Change](https://openreview.net/forum?id=sExnSJkndM) (Jihoo Lee, ICLR 2027).

propreach computes how an event's expected count per response changes from a predecessor checkpoint B to a successor T, and splits that change exactly, by teacher forcing, into two parts. The change in propensity is how much more or less likely T is than B to produce the event at the same contexts, the contexts T reaches. The change in reach is how much B's own count changes when B is placed in T's contexts instead of its own.

## Installation

Requires Python 3.10 or later.

```bash
git clone https://github.com/numberingai/propreach
cd propreach
pip install -e .
```

To include the test suite dependencies:

```bash
pip install -e ".[test]"
```

## Quickstart

### 1. Reproduce Figure 1 (CPU, no model download)

This script reproduces Figure 1 of the paper from the stored per-prompt counts (`Olmo-3-1025-7B` to `Olmo-3-7B-RL-Zero-Code`, 31 line-opening connectives, 600 model-written prompts, released format, first 384 tokens).

```bash
python examples/figure1_from_paper.py
```

Output:

```text
Quantity       Estimate [95% CI]        Note
--------------------------------------------
c_B(B)         1.022 [0.987, 1.055]
c_B(T)         1.380 [1.343, 1.417]
c_T(B)         0.948 [0.913, 0.981]
c_T(T)         1.224 [1.186, 1.262]
delta_gen      0.202 [0.165, 0.241]     +
delta_prop     -0.156 [-0.170, -0.145]  -
delta_reach    0.358 [0.324, 0.396]     +
delta_prop^B   -0.074 [-0.082, -0.067]  -
delta_reach^B  0.276 [0.243, 0.313]     +
p              -0.776 [-0.985, -0.628]  reach-carried
p^B            -0.367 [-0.469, -0.289]  reach-carried
rho            1.128 [1.116, 1.140]
```

### 2. Run on model checkpoints

Python (one-call API):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from propreach import PolicyConfig, TokenSetEvent, generate_responses, run_split

prompts = [("p0", "Explain why the sky is blue.\n\n"), ("p1", "List three prime numbers.\n\n")]
policy = PolicyConfig(temperature=0.7, top_p=0.95)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
event = TokenSetEvent([tok("However", add_special_tokens=False)["input_ids"][0]])

model_b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
model_t = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
recs_b = generate_responses(model_b, tok, prompts, policy, n_responses=2, max_new_tokens=64, seed=0)
recs_t = generate_responses(model_t, tok, prompts, policy, n_responses=2, max_new_tokens=64, seed=1)

result = run_split(model_b, model_t, tok, recs_b, recs_t, event, policy)
print(result.format_table())
```

To save `recs_b` and `recs_t` as JSONL files for the command line:

```python
from propreach import write_responses_jsonl

write_responses_jsonl("pred.jsonl", recs_b)
write_responses_jsonl("succ.jsonl", recs_t)
```

Command line (from two JSONL files of stored responses):

```bash
propreach split \
  --predecessor Qwen/Qwen2.5-0.5B \
  --successor Qwen/Qwen2.5-0.5B-Instruct \
  --predecessor-responses pred.jsonl \
  --successor-responses succ.jsonl \
  --tokens "However,Additionally,Furthermore,Finally" \
  --window 128 \
  --output-json split.json
```

The `--window` flag (alias `--cap`, and the `window` argument in `run_split`) sets the scoring window, counting the event over the first `N` token positions of each response (up to and including its first stop token); when omitted, every stored response position up to and including the first stop token is scored.

See [examples/quickstart.py](examples/quickstart.py) for a complete runnable model-based script and [examples/reproduce_paper.md](examples/reproduce_paper.md) for instructions on reproducing the paper's tables from the OpenReview supplementary material.

## Input format

Stored responses are JSONL files with one JSON object per line:

```json
{
  "prompt_id": "p0",
  "response_index": 0,
  "rendered_prompt": "<|im_start|>user\nExplain why the sky is blue.<|im_end|>\n<|im_start|>assistant\n",
  "token_ids": [785, 13180, 374, 6437, 13, 151645],
  "decoding": {"temperature": 0.7, "top_p": 0.95, "greedy": false, "stop_ids": [151645]}
}
```

Scoring always reads the stored `token_ids` directly and never re-encodes response text.

## Events

Every event is judged from the response text up to and including the candidate next token.

- `TokenSetEvent`: `TokenSetEvent([3473, 3684])` matches any candidate next token in a fixed set of vocabulary ids.
- `StringEvent`: `StringEvent("python")` matches candidates that complete a target string for the first time in the response (case-insensitive by default).
- `RegexEvent`: `RegexEvent(r"\bwait\b", flags=re.IGNORECASE)` matches candidates whose addition causes a regular expression match to newly end at that token.
- `JudgeEvent`: `JudgeEvent(judge_fn, prefilter=cheap_fn)` wraps any `judge(text) -> bool` callable with an optional prefilter and an exact-text cache.
- `FirstOccurrence`: `FirstOccurrence(TokenSetEvent([3473]))` scores only positions before the wrapped event's first occurrence in the response.
- `Where`: `para_break = tok("\n\n", add_special_tokens=False)["input_ids"][0]; Where(lambda prefix: len(prefix) > 0 and prefix[-1] == para_break, event)` scores only positions where a predicate on `token_ids` so far is true (here, right after a paragraph break).

## Outputs

All counts and differences are expected occurrences per response, with 95% central prompt-clustered bootstrap intervals (2,000 draws sharing one multiplicity draw per replicate). Directions are reported only when the interval excludes zero.

| Quantity | Meaning |
|---|---|
| `c_B(B)`, `c_B(T)`, `c_T(B)`, `c_T(T)` | `c_M(S)` is model `M`'s teacher-forced expected count on the responses sampled from `S`. The subscript is the scoring model and the argument is whose responses are scored. |
| `delta_gen` | Counted change `c_T(T) - c_B(B)`. |
| `delta_prop` | Change in propensity at the successor's reference `c_T(T) - c_B(T)`. |
| `delta_reach` | Change in reach at the successor's reference `c_B(T) - c_B(B)`. |
| `delta_prop^B` | Change in propensity at the predecessor's reference `c_T(B) - c_B(B)`. |
| `delta_reach^B` | Change in reach at the predecessor's reference `c_T(T) - c_T(B)`. Equal to the total indirect effect of Appendix B.1 of the paper. |
| `p`, `p^B` | Propensity share `delta_prop / delta_gen` and `delta_prop^B / delta_gen` (omitted when `delta_gen`'s interval includes zero). |
| `rho` | Predecessor-to-successor count ratio on the successor's responses `c_B(T) / c_T(T)`. |
| Carrier label | Assigned at each reference, from `p`'s interval and likewise from `p^B`'s: `propensity-carried` if the interval lies above 0.5, `reach-carried` if it lies below 0.5, `mixed` otherwise, and none if `delta_gen`'s interval includes zero. |

## Checks

- `calibration_check`: Verifies that, for each model, the ratio of its teacher-forced count to its sampled count on its own responses lies within 0.1 of 1 (in `[0.9, 1.1]`), and for word lists that the two counts rank the token ids at a Spearman correlation of at least 0.95.
- `equal_rendering_check`: Verifies the rendered prompts behind all four counts match byte for byte (or match per model under the bare rendering).
- `round_trip_check`: Re-encodes each stored response's text and reports responses whose token ids differ from the stored ids, counting trailing-stop-id mismatches separately.

## Citation

```bibtex
@inproceedings{lee2027what,
  author    = {Jihoo Lee},
  title     = {What a Model Does Versus Where It Goes: Decomposing Post-Training Behavioral Change},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://openreview.net/forum?id=sExnSJkndM}
}
```
