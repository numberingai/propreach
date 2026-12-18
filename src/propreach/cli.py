"""Command-line interface for propreach."""

from __future__ import annotations

import argparse
import gc
import json
import re
from pathlib import Path
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .checks import calibration_check, equal_rendering_check
from .events import Event, FirstOccurrence, RegexEvent, StringEvent, TokenSetEvent
from .io import ResponseRecord, read_responses_jsonl
from .policy import PolicyConfig
from .scoring import aggregate_by_prompt, score_responses
from .split import DEFAULT_N_DRAWS, DEFAULT_SEED, compute_split


def _resolve_torch_dtype(name: str) -> torch.dtype | str:
    mapping = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype {name!r}; choose from {sorted(mapping)}.")
    return mapping[name]


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _build_event(args: argparse.Namespace, tokenizer: Any) -> Event:
    event: Event
    if args.token_ids is not None:
        ids = [int(x.strip()) for x in args.token_ids.split(",") if x.strip()]
        if not ids:
            raise ValueError("--token-ids must list at least one integer token id.")
        event = TokenSetEvent(ids)
    elif args.tokens is not None:
        ids = []
        for piece in args.tokens.split(","):
            if not piece:
                continue
            enc = tokenizer(piece, add_special_tokens=False)["input_ids"]
            if len(enc) != 1:
                raise ValueError(
                    f"Token string {piece!r} encoded to {len(enc)} ids ({enc}); "
                    "pass single-token strings or use --token-ids / --string."
                )
            ids.append(int(enc[0]))
        if not ids:
            raise ValueError("--tokens must specify at least one token string.")
        event = TokenSetEvent(ids)
    elif args.string is not None:
        event = StringEvent(args.string, case_sensitive=bool(args.case_sensitive))
    elif args.regex is not None:
        flags = 0 if args.case_sensitive else re.IGNORECASE
        event = RegexEvent(args.regex, flags=flags)
    else:
        raise ValueError("Specify one event option: --token-ids, --tokens, --string or --regex.")

    if args.first_occurrence:
        event = FirstOccurrence(event)
    return event


def _load_model_and_tokenizer(
    model_name: str,
    device: str,
    dtype_name: str,
) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=_resolve_torch_dtype(dtype_name),
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def _rebind_prompts(
    records: Sequence[ResponseRecord],
    prompt_map: dict[str, str],
) -> list[ResponseRecord]:
    out: list[ResponseRecord] = []
    for rec in records:
        if rec.prompt_id not in prompt_map:
            raise SystemExit(f"Prompt {rec.prompt_id!r} missing when pairing bare renderings.")
        out.append(
            ResponseRecord(
                prompt_id=rec.prompt_id,
                response_index=rec.response_index,
                rendered_prompt=prompt_map[rec.prompt_id],
                token_ids=list(rec.token_ids),
                temperature=rec.temperature,
                top_p=rec.top_p,
                greedy=rec.greedy,
                stop_ids=list(rec.stop_ids) if rec.stop_ids is not None else None,
                prompt_token_ids=None,
                text=rec.text,
            )
        )
    return out


def _run_split(args: argparse.Namespace) -> int:
    pred_records = read_responses_jsonl(args.predecessor_responses)
    succ_records = read_responses_jsonl(args.successor_responses)

    if args.bare:
        pred_prompts = {r.prompt_id: r.rendered_prompt for r in pred_records}
        succ_prompts = {r.prompt_id: r.rendered_prompt for r in succ_records}
        succ_for_pred = _rebind_prompts(succ_records, pred_prompts)
        pred_for_succ = _rebind_prompts(pred_records, succ_prompts)
    else:
        succ_for_pred = succ_records
        pred_for_succ = pred_records

    rendering = equal_rendering_check(
        pred_records,
        succ_for_pred,
        pred_for_succ,
        succ_records,
        bare=bool(args.bare),
    )
    if not rendering.passed:
        raise SystemExit(
            "Equal-rendering check failed:\n" + "\n".join(rendering.details[:10])
        )

    policy: PolicyConfig | None = None
    if args.greedy or args.temperature is not None or args.top_p is not None:
        policy = PolicyConfig(
            temperature=0.0 if args.greedy else (args.temperature if args.temperature is not None else 0.7),
            top_p=args.top_p if args.top_p is not None else 0.95,
            greedy=bool(args.greedy),
        )

    device = args.device or _default_device()
    window = args.window if args.window is not None else args.cap

    pred_model, pred_tok = _load_model_and_tokenizer(args.predecessor, device, args.dtype)
    event_b = _build_event(args, pred_tok)
    scored_bb = score_responses(
        pred_model,
        pred_tok,
        pred_records,
        event_b,
        policy=policy,
        window=window,
        batch_size=args.batch_size,
        device=device,
    )
    scored_bt = score_responses(
        pred_model,
        pred_tok,
        succ_for_pred,
        event_b,
        policy=policy,
        window=window,
        batch_size=args.batch_size,
        device=device,
    )
    del pred_model
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    succ_model, succ_tok = _load_model_and_tokenizer(args.successor, device, args.dtype)
    event_t = _build_event(args, succ_tok)
    scored_tb = score_responses(
        succ_model,
        succ_tok,
        pred_for_succ,
        event_t,
        policy=policy,
        window=window,
        batch_size=args.batch_size,
        device=device,
    )
    scored_tt = score_responses(
        succ_model,
        succ_tok,
        succ_records,
        event_t,
        policy=policy,
        window=window,
        batch_size=args.batch_size,
        device=device,
    )
    del succ_model
    gc.collect()

    prompt_ids, bb_num, bb_den = aggregate_by_prompt(scored_bb)
    _, bt_num, bt_den = aggregate_by_prompt(scored_bt, prompt_ids=prompt_ids)
    _, tb_num, _ = aggregate_by_prompt(scored_tb, prompt_ids=prompt_ids)
    _, tt_num, _ = aggregate_by_prompt(scored_tt, prompt_ids=prompt_ids)

    split_res = compute_split(
        bb_num,
        bt_num,
        tb_num,
        tt_num,
        responses_per_prompt_b=bb_den,
        responses_per_prompt_t=bt_den,
        n_draws=args.n_draws,
        seed=args.seed,
    )

    cal_b = calibration_check(
        [r.expected_count for r in scored_bb],
        [r.sampled_count for r in scored_bb],
    )
    cal_t = calibration_check(
        [r.expected_count for r in scored_tt],
        [r.sampled_count for r in scored_tt],
    )

    print(split_res.format_table())
    print(
        f"\nCalibration ratio: predecessor={cal_b.pooled_ratio:.3f} "
        f"({'pass' if cal_b.passed else 'fail'}), "
        f"successor={cal_t.pooled_ratio:.3f} "
        f"({'pass' if cal_t.passed else 'fail'})"
    )

    if args.output_json is not None:
        payload = {
            "predecessor": args.predecessor,
            "successor": args.successor,
            "window": window,
            "split": split_res.to_dict(),
            "checks": {
                "equal_rendering": rendering.to_dict(),
                "calibration_predecessor": cal_b.to_dict(),
                "calibration_successor": cal_t.to_dict(),
            },
        }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``propreach`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="propreach",
        description="Decompose post-training behavioral change into propensity and reach.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sp = subparsers.add_parser(
        "split",
        help="Teacher-force two checkpoints on stored responses and compute the split.",
    )
    sp.add_argument("--predecessor", required=True, help="Predecessor Hugging Face model name or path.")
    sp.add_argument("--successor", required=True, help="Successor Hugging Face model name or path.")
    sp.add_argument(
        "--predecessor-responses",
        required=True,
        help="JSONL file of stored responses sampled from the predecessor.",
    )
    sp.add_argument(
        "--successor-responses",
        required=True,
        help="JSONL file of stored responses sampled from the successor.",
    )

    ev_group = sp.add_mutually_exclusive_group(required=True)
    ev_group.add_argument("--token-ids", help="Comma-separated vocabulary token ids.")
    ev_group.add_argument("--tokens", help="Comma-separated single-token strings.")
    ev_group.add_argument("--string", help="Target substring for StringEvent (first occurrence).")
    ev_group.add_argument("--regex", help="Regular expression for RegexEvent.")

    sp.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Make --string or --regex case-sensitive (default is case-insensitive).",
    )
    sp.add_argument(
        "--first-occurrence",
        action="store_true",
        help="Wrap the event in FirstOccurrence so only positions before the first hit are scored.",
    )
    sp.add_argument("--window", type=int, default=None, help="Scoring window in response tokens.")
    sp.add_argument("--cap", type=int, default=None, help="Alias for --window.")
    sp.add_argument("--temperature", type=float, default=None, help="Override sampling temperature.")
    sp.add_argument("--top-p", type=float, default=None, help="Override nucleus top-p.")
    sp.add_argument("--greedy", action="store_true", help="Score under greedy decoding.")
    sp.add_argument("--batch-size", type=int, default=8, help="Forward-pass batch size.")
    sp.add_argument("--device", default=None, help="Compute device (cpu, cuda, mps).")
    sp.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "float16", "bfloat16"),
        help="Model weight dtype.",
    )
    sp.add_argument(
        "--bare",
        action="store_true",
        help="Apply the bare-rendering rule for the equal-rendering check.",
    )
    sp.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Bootstrap random seed.")
    sp.add_argument(
        "--n-draws",
        type=int,
        default=DEFAULT_N_DRAWS,
        help="Number of prompt-clustered bootstrap draws.",
    )
    sp.add_argument("--output-json", default=None, help="Optional path to write JSON results.")
    sp.set_defaults(func=_run_split)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``propreach`` command-line tool."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
