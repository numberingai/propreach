# propreach

`propreach` computes the change in an event's expected count per response between two language model checkpoints, a predecessor `B` and a successor `T`, and splits it exactly by teacher forcing into two additive parts: a change in propensity (how differently the predecessor behaves on the successor's contexts) and a change in reach (how much of the change comes from the contexts the successor's earlier choices reach).

## Installation

Requires Python 3.10 or later.

```bash
pip install -e .
```

To include the test suite dependencies:

```bash
pip install -e ".[test]"
```

## Quickstart

### Command line

Given two JSONL files of stored responses sampled from the predecessor and successor:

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

### Python

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from propreach import (
    PolicyConfig,
    TokenSetEvent,
    aggregate_by_prompt,
    compute_split,
    generate_responses,
    score_responses,
)

prompts = [("p0", "Explain why the sky is blue.\n\n"), ("p1", "List three prime numbers.\n\n")]
policy = PolicyConfig(temperature=0.7, top_p=0.95)

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
event = TokenSetEvent([tok("However", add_special_tokens=False)["input_ids"][0]])

model_b = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
recs_b = generate_responses(model_b, tok, prompts, policy, n_responses=2, max_new_tokens=64, seed=0)

model_t = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
recs_t = generate_responses(model_t, tok, prompts, policy, n_responses=2, max_new_tokens=64, seed=1)

sc_bb = score_responses(model_b, tok, recs_b, event, policy)
sc_bt = score_responses(model_b, tok, recs_t, event, policy)
sc_tb = score_responses(model_t, tok, recs_b, event, policy)
sc_tt = score_responses(model_t, tok, recs_t, event, policy)

pids, bb, den_b = aggregate_by_prompt(sc_bb)
_, bt, den_t = aggregate_by_prompt(sc_bt, prompt_ids=pids)
_, tb, _ = aggregate_by_prompt(sc_tb, prompt_ids=pids)
_, tt, _ = aggregate_by_prompt(sc_tt, prompt_ids=pids)

result = compute_split(bb, bt, tb, tt, responses_per_prompt_b=den_b, responses_per_prompt_t=den_t)
print(result.format_table())
```

See [examples/quickstart.py](examples/quickstart.py) for a complete runnable script and [examples/reproduce_paper.md](examples/reproduce_paper.md) for instructions on reproducing the paper's tables from the OpenReview supplementary material.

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
- `Where`: `Where(lambda prefix: len(prefix) > 0 and prefix[-1] == 271, event)` scores only positions where a predicate on `token_ids` so far is true.

## Outputs

All counts and differences are expected occurrences per response, with 95% central prompt-clustered bootstrap intervals (2,000 draws sharing one multiplicity draw per replicate). Directions are reported only when the interval excludes zero.

| Quantity | Meaning |
|---|---|
| `c_B(B)`, `c_B(T)`, `c_T(B)`, `c_T(T)` | Teacher-forced expected count of model `B` or `T` on responses sampled from `B` or `T`. |
| `delta_gen` | Counted change `c_T(T) - c_B(B)`. |
| `delta_prop` | Change in propensity at the successor's reference `c_T(T) - c_B(T)`. |
| `delta_reach` | Change in reach at the successor's reference `c_B(T) - c_B(B)`. |
| `delta_prop^B` | Change in propensity at the predecessor's reference `c_T(B) - c_B(B)`. |
| `delta_reach^B` | Change in reach at the predecessor's reference `c_T(T) - c_T(B)`. |
| `p`, `p^B` | Propensity share `delta_prop / delta_gen` and `delta_prop^B / delta_gen` (omitted when `delta_gen`'s interval includes zero). |
| `rho` | Predecessor-to-successor count ratio on the successor's responses `c_B(T) / c_T(T)`. |
| Carrier label | `propensity-carried` if `p`'s interval lies above 0.5, `reach-carried` if below 0.5, `mixed` otherwise, and none if `delta_gen`'s interval includes zero. |

## Checks

- `calibration_check`: Verifies each model's teacher-forced count on its own responses is within 0.1 of its sampled count (ratio in `[0.9, 1.1]`), and for word lists that the Spearman correlation across token ids is at least 0.95.
- `equal_rendering_check`: Verifies the rendered prompts behind all four counts match byte for byte (or match per model under the bare rendering).
- `round_trip_check`: Re-encodes each stored response's text and reports responses whose token ids differ from the stored ids, counting trailing-stop-id mismatches separately.

## Citation

```bibtex
@inproceedings{lee2027propreach,
  author    = {Jihoo Lee},
  title     = {What a Model Does Versus Where It Goes: Decomposing Post-Training Behavioral Change},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
