"""Quickstart example: sample from Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct and run a split."""

from __future__ import annotations

import gc
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from propreach import (
    PolicyConfig,
    TokenSetEvent,
    aggregate_by_prompt,
    calibration_check,
    compute_split,
    equal_rendering_check,
    generate_responses,
    score_responses,
)

PREDECESSOR = "Qwen/Qwen2.5-0.5B"
SUCCESSOR = "Qwen/Qwen2.5-0.5B-Instruct"

PROMPTS = [
    ("p00", "Explain why the sky appears blue during the day."),
    ("p01", "Give two advantages and two drawbacks of remote work."),
    ("p02", "Compare Python lists and tuples in a few sentences."),
    ("p03", "Why do seasons change over the course of a year?"),
    ("p04", "Summarize the main steps of photosynthesis."),
    ("p05", "Explain the difference between HTTP and HTTPS."),
    ("p06", "Describe how a binary search algorithm works."),
    ("p07", "What causes ocean tides on Earth?"),
    ("p08", "Compare electric cars and gasoline cars briefly."),
    ("p09", "Explain why ice floats on liquid water."),
    ("p10", "Give three practical tips for writing clearer prose."),
    ("p11", "Describe the role of a compiler versus an interpreter."),
    ("p12", "Why do airplanes fly at high altitudes?"),
    ("p13", "Explain what inflation means in everyday terms."),
    ("p14", "Compare renewable and non-renewable energy sources."),
    ("p15", "How does a vaccine help the immune system?"),
    ("p16", "Describe two ways to reduce overfitting in machine learning."),
    ("p17", "Explain why deserts are often cold at night."),
    ("p18", "Compare depth-first search and breadth-first search."),
    ("p19", "Summarize why version control is useful for software teams."),
]

CONNECTIVE_WORDS = [
    "However",
    " However",
    "Additionally",
    " Additionally",
    "Furthermore",
    " Furthermore",
    "Moreover",
    " Moreover",
    "Finally",
    " Finally",
    "Therefore",
    " Therefore",
    "First",
    " First",
    "Second",
    " Second",
]


def select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def render_prompts(tokenizer: AutoTokenizer) -> list[tuple[str, str]]:
    rendered: list[tuple[str, str]] = []
    for pid, user_text in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        rendered.append((pid, text))
    return rendered


def resolve_token_ids(tokenizer: AutoTokenizer) -> list[int]:
    ids: list[int] = []
    for word in CONNECTIVE_WORDS:
        encoded = tokenizer(word, add_special_tokens=False)["input_ids"]
        if len(encoded) == 1:
            ids.append(int(encoded[0]))
    return sorted(set(ids))


def main() -> None:
    t0 = time.perf_counter()
    device = select_device()
    dtype = torch.float32
    policy = PolicyConfig(temperature=0.7, top_p=0.95)
    n_responses = 2
    max_new_tokens = 96

    print(f"Device: {device}")
    tok_t = AutoTokenizer.from_pretrained(SUCCESSOR)
    rendered = render_prompts(tok_t)
    token_ids = resolve_token_ids(tok_t)
    event = TokenSetEvent(token_ids)
    stop_ids = [tok_t.eos_token_id] if isinstance(tok_t.eos_token_id, int) else []
    print(f"Prompts: {len(rendered)}, responses/prompt: {n_responses}, event token ids: {len(token_ids)}")

    # 1. Sample from predecessor B.
    model_b = AutoModelForCausalLM.from_pretrained(PREDECESSOR, dtype=dtype).to(device)
    model_b.eval()
    recs_b = generate_responses(
        model_b,
        tok_t,
        rendered,
        policy=policy,
        n_responses=n_responses,
        max_new_tokens=max_new_tokens,
        stop_ids=stop_ids,
        batch_size=10,
        seed=100,
        device=device,
    )
    sc_bb = score_responses(model_b, tok_t, recs_b, event, policy=policy, batch_size=10, device=device)

    # 2. Sample from successor T and score T on both response sets.
    del model_b
    gc.collect()
    model_t = AutoModelForCausalLM.from_pretrained(SUCCESSOR, dtype=dtype).to(device)
    model_t.eval()
    recs_t = generate_responses(
        model_t,
        tok_t,
        rendered,
        policy=policy,
        n_responses=n_responses,
        max_new_tokens=max_new_tokens,
        stop_ids=stop_ids,
        batch_size=10,
        seed=200,
        device=device,
    )
    sc_tb = score_responses(model_t, tok_t, recs_b, event, policy=policy, batch_size=10, device=device)
    sc_tt = score_responses(model_t, tok_t, recs_t, event, policy=policy, batch_size=10, device=device)

    # 3. Score predecessor B on successor T's responses.
    del model_t
    gc.collect()
    model_b = AutoModelForCausalLM.from_pretrained(PREDECESSOR, dtype=dtype).to(device)
    model_b.eval()
    sc_bt = score_responses(model_b, tok_t, recs_t, event, policy=policy, batch_size=10, device=device)
    del model_b
    gc.collect()

    rend_check = equal_rendering_check(recs_b, recs_t, recs_b, recs_t, bare=False)
    cal_b = calibration_check([r.expected_count for r in sc_bb], [r.sampled_count for r in sc_bb])
    cal_t = calibration_check([r.expected_count for r in sc_tt], [r.sampled_count for r in sc_tt])

    pids, bb_num, bb_den = aggregate_by_prompt(sc_bb)
    _, bt_num, bt_den = aggregate_by_prompt(sc_bt, prompt_ids=pids)
    _, tb_num, _ = aggregate_by_prompt(sc_tb, prompt_ids=pids)
    _, tt_num, _ = aggregate_by_prompt(sc_tt, prompt_ids=pids)

    result = compute_split(
        bb_num,
        bt_num,
        tb_num,
        tt_num,
        responses_per_prompt_b=bb_den,
        responses_per_prompt_t=bt_den,
        n_draws=2000,
        seed=20270118,
    )

    elapsed = time.perf_counter() - t0
    print()
    print(result.format_table())
    print()
    print(f"Equal rendering: {'pass' if rend_check.passed else 'fail'}")
    print(
        f"Calibration: predecessor={cal_b.pooled_ratio:.3f} ({'pass' if cal_b.passed else 'fail'}), "
        f"successor={cal_t.pooled_ratio:.3f} ({'pass' if cal_t.passed else 'fail'})"
    )
    print(f"Elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
