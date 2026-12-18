"""End-to-end test for the ``propreach split`` CLI with mock checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from propreach import cli
from propreach.io import ResponseRecord, write_responses_jsonl


class _MockCLITok:
    pad_token_id = 0
    eos_token_id = 3

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        if text == "E":
            return {"input_ids": [2]}
        return {"input_ids": [0, 1]}

    def decode(self, ids: list[int], **kwargs: object) -> str:
        return " ".join(str(i) for i in ids)


class _MockCLILM:
    def __init__(self, event_logit: float) -> None:
        self.event_logit = event_logit

    def to(self, device: str) -> "_MockCLILM":
        return self

    def eval(self) -> "_MockCLILM":
        return self

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, 4), dtype=torch.float32)
        logits[:, :, 2] = self.event_logit
        return SimpleNamespace(logits=logits)


def test_cli_split_writes_json_and_prints_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pred_path = tmp_path / "pred.jsonl"
    succ_path = tmp_path / "succ.jsonl"
    out_json = tmp_path / "out.json"

    pred_recs = [
        ResponseRecord(f"p{i}", 0, f"Prompt {i}\n", [1, 2, 1, 3], temperature=1.0, top_p=1.0)
        for i in range(12)
    ]
    succ_recs = [
        ResponseRecord(f"p{i}", 0, f"Prompt {i}\n", [2, 2, 1, 3], temperature=1.0, top_p=1.0)
        for i in range(12)
    ]
    write_responses_jsonl(pred_path, pred_recs)
    write_responses_jsonl(succ_path, succ_recs)

    def fake_load(name: str, device: str, dtype_name: str) -> tuple[_MockCLILM, _MockCLITok]:
        return (_MockCLILM(0.0 if name == "model-b" else 1.5), _MockCLITok())

    monkeypatch.setattr(cli, "_load_model_and_tokenizer", fake_load)

    rc = cli.main(
        [
            "split",
            "--predecessor",
            "model-b",
            "--successor",
            "model-t",
            "--predecessor-responses",
            str(pred_path),
            "--successor-responses",
            str(succ_path),
            "--token-ids",
            "2",
            "--window",
            "4",
            "--n-draws",
            "200",
            "--device",
            "cpu",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "delta_gen" in stdout
    assert "delta_prop" in stdout
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["split"]["n_prompts"] == 12
    assert payload["checks"]["equal_rendering"]["passed"] is True
