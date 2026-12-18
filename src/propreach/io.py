"""JSONL reading and writing for stored model responses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .policy import PolicyConfig


@dataclass
class ResponseRecord:
    """One stored response for teacher-forced scoring.

    Attributes:
        prompt_id: Identifier of the prompt.
        response_index: Zero-based index of this response for the prompt.
        rendered_prompt: Exact prompt string passed to the model's tokenizer.
        token_ids: Stored sampled response token ids (including any trailing
            stop token id that ended generation).
        temperature: Sampling temperature used to generate the response.
        top_p: Nucleus threshold used to generate the response.
        greedy: Whether the response was generated greedily.
        stop_ids: Optional stop token ids active during generation.
        prompt_token_ids: Optional pre-tokenized prompt ids.
        text: Optional stored decoded response text.
    """

    prompt_id: str
    response_index: int
    rendered_prompt: str
    token_ids: list[int]
    temperature: float = 0.7
    top_p: float = 0.95
    greedy: bool = False
    stop_ids: list[int] | None = None
    prompt_token_ids: list[int] | None = None
    text: str | None = None

    @property
    def policy(self) -> PolicyConfig:
        """Return the ``PolicyConfig`` recorded for this response."""
        return PolicyConfig(
            temperature=self.temperature,
            top_p=self.top_p,
            greedy=self.greedy,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record to a JSON-compatible dictionary."""
        decoding: dict[str, Any] = {
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "greedy": bool(self.greedy or self.temperature == 0.0),
        }
        if self.stop_ids is not None:
            decoding["stop_ids"] = [int(i) for i in self.stop_ids]
        rec: dict[str, Any] = {
            "prompt_id": str(self.prompt_id),
            "response_index": int(self.response_index),
            "rendered_prompt": str(self.rendered_prompt),
            "token_ids": [int(i) for i in self.token_ids],
            "decoding": decoding,
        }
        if self.prompt_token_ids is not None:
            rec["prompt_token_ids"] = [int(i) for i in self.prompt_token_ids]
        if self.text is not None:
            rec["text"] = str(self.text)
        return rec

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResponseRecord":
        """Deserialize a record from a parsed JSON object."""
        decoding = data.get("decoding") or {}
        temperature = float(decoding.get("temperature", data.get("temperature", 0.7)))
        top_p = float(decoding.get("top_p", data.get("top_p", 0.95)))
        greedy = bool(decoding.get("greedy", data.get("greedy", temperature == 0.0)))
        raw_stop = decoding.get("stop_ids", data.get("stop_ids"))
        stop_ids = [int(i) for i in raw_stop] if raw_stop is not None else None
        raw_prompt_ids = data.get("prompt_token_ids")
        prompt_token_ids = (
            [int(i) for i in raw_prompt_ids] if raw_prompt_ids is not None else None
        )
        return cls(
            prompt_id=str(data["prompt_id"]),
            response_index=int(data["response_index"]),
            rendered_prompt=str(data["rendered_prompt"]),
            token_ids=[int(i) for i in data["token_ids"]],
            temperature=temperature,
            top_p=top_p,
            greedy=greedy,
            stop_ids=stop_ids,
            prompt_token_ids=prompt_token_ids,
            text=str(data["text"]) if data.get("text") is not None else None,
        )


def write_responses_jsonl(
    path: str | Path,
    records: Sequence[ResponseRecord],
) -> None:
    """Write response records as JSONL, one JSON object per line.

    Args:
        path: Output file path. Parent directories are created if needed.
        records: Response records to serialize.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")


def read_responses_jsonl(path: str | Path) -> list[ResponseRecord]:
    """Read response records from a JSONL file.

    Args:
        path: Input JSONL file path.

    Returns:
        List of ``ResponseRecord`` objects in file order.
    """
    records: list[ResponseRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            records.append(ResponseRecord.from_dict(obj))
    return records
