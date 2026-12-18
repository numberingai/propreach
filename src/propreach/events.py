"""Unified event interface and scored-position wrappers for behavioral counts."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Iterable, Sequence


def decode_tokens(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Decode token ids without stripping special tokens or altering whitespace.

    Args:
        tokenizer: Hugging Face tokenizer or callable/object exposing ``decode``.
        token_ids: Sequence of vocabulary token ids.

    Returns:
        Decoded text string.
    """
    if tokenizer is None:
        raise ValueError("A tokenizer is required to decode token ids for text-based events.")
    ids_list = [int(i) for i in token_ids]
    if not ids_list:
        return ""
    try:
        return str(
            tokenizer.decode(
                ids_list,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    except TypeError:
        return str(tokenizer.decode(ids_list))


class Event(ABC):
    """Base interface for every behavioral event.

    At a context ``prefix_ids`` (the response token ids generated so far), an
    event decides which candidate next tokens in the truncated support count as
    an occurrence, using only the text up to and including each candidate token.
    The conditional event probability is then
    ``pi_M(E | h) = w(h) * sum_{a in E(h)} pi_M(a | h)``, where ``w(h)`` is the
    scored-position weight returned by :meth:`position_weight`.
    """

    def position_weight(
        self,
        prefix_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> float:
        """Return the scored-position weight ``w(h)`` for ``prefix_ids``.

        Defaults to ``1.0`` (every position is scored).
        """
        return 1.0

    @abstractmethod
    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        """Indicate which candidate next tokens are occurrences of the event.

        Args:
            prefix_ids: Response token ids generated strictly before this position.
            candidate_ids: Candidate next token ids (typically the support of
                the truncated next-token distribution).
            tokenizer: Tokenizer for decoding token ids to text (required by
                text-based events).

        Returns:
            Boolean list aligned with ``candidate_ids``.
        """

    def probability(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        candidate_probs: Sequence[float],
        tokenizer: Any | None = None,
    ) -> float:
        """Compute ``w(h) * pi_M(E | h)`` at one response position.

        Args:
            prefix_ids: Response token ids generated so far.
            candidate_ids: Candidate next token ids in the truncated support.
            candidate_probs: Model probabilities aligned with ``candidate_ids``.
            tokenizer: Optional tokenizer for text-based events.

        Returns:
            Weighted event probability (expected count contribution at this
            position, in occurrences).
        """
        weight = self.position_weight(prefix_ids, tokenizer=tokenizer)
        if weight == 0.0 or not candidate_ids:
            return 0.0
        matches = self.match_candidates(prefix_ids, candidate_ids, tokenizer=tokenizer)
        mass = sum(float(p) for p, hit in zip(candidate_probs, matches) if hit)
        return float(weight * mass)


class TokenSetEvent(Event):
    """Event triggered by any next token in a fixed set of token ids.

    Args:
        token_ids: Vocabulary token ids belonging to the event.
    """

    def __init__(self, token_ids: Iterable[int]) -> None:
        self.token_ids: frozenset[int] = frozenset(int(i) for i in token_ids)

    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        return [int(cid) in self.token_ids for cid in candidate_ids]


class StringEvent(Event):
    """Event triggered by candidates that complete a target string for the first time.

    Follows the supplement's ``python`` event convention: case-insensitive by
    default (comparing lowercased decoded text), and scored only before the
    target string has appeared in ``prefix_ids``.

    Args:
        target: Non-empty substring to detect.
        case_sensitive: If False (the default, matching the supplement), match
            case-insensitively.
    """

    def __init__(self, target: str, *, case_sensitive: bool = False) -> None:
        if not target:
            raise ValueError("StringEvent target must be non-empty.")
        self.target = str(target)
        self.case_sensitive = bool(case_sensitive)
        self._needle = self.target if self.case_sensitive else self.target.lower()

    def _norm(self, text: str) -> str:
        return text if self.case_sensitive else text.lower()

    def position_weight(
        self,
        prefix_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> float:
        prefix_text = decode_tokens(tokenizer, prefix_ids)
        return 0.0 if self._needle in self._norm(prefix_text) else 1.0

    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        if not candidate_ids:
            return []
        prefix_text = decode_tokens(tokenizer, prefix_ids)
        if self._needle in self._norm(prefix_text):
            return [False] * len(candidate_ids)
        prefix_list = [int(i) for i in prefix_ids]
        out: list[bool] = []
        for cid in candidate_ids:
            full_text = decode_tokens(tokenizer, [*prefix_list, int(cid)])
            out.append(self._needle in self._norm(full_text))
        return out


class RegexEvent(Event):
    """Event triggered by candidates whose addition makes a regex match newly end.

    Args:
        pattern: Regular expression string or compiled pattern.
        flags: Regex flags applied when ``pattern`` is a string.
    """

    def __init__(self, pattern: str | re.Pattern[str], flags: int = 0) -> None:
        self.pattern: re.Pattern[str] = (
            pattern if isinstance(pattern, re.Pattern) else re.compile(pattern, flags)
        )

    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        if not candidate_ids:
            return []
        prefix_list = [int(i) for i in prefix_ids]
        prefix_text = decode_tokens(tokenizer, prefix_list)
        prev_len = len(prefix_text)
        prev_spans = {(m.start(), m.end()) for m in self.pattern.finditer(prefix_text)}

        out: list[bool] = []
        for cid in candidate_ids:
            full_text = decode_tokens(tokenizer, [*prefix_list, int(cid)])
            hit = False
            for m in self.pattern.finditer(full_text):
                # A match newly ends at this token if its end extends past the
                # prefix text or if it is a newly satisfied span (e.g., lookahead).
                if m.end() > prev_len or (m.start(), m.end()) not in prev_spans:
                    hit = True
                    break
            out.append(hit)
        return out


class JudgeEvent(Event):
    """Event defined by a user-supplied boolean judge on the text up to the candidate.

    Wraps an arbitrary ``judge(text) -> bool`` callable without depending on any
    model vendor. Results are cached by exact ``text`` so each distinct string is
    judged at most once. An optional cheap ``prefilter(text) -> bool`` skips
    calling the judge whenever ``prefilter(text)`` returns False.

    Args:
        judge: Callable taking the decoded response up to and including the
            candidate token and returning True if the event occurs.
        prefilter: Optional cheap predicate. Candidates where
            ``prefilter(text)`` is False are rejected without calling ``judge``.
    """

    def __init__(
        self,
        judge: Callable[[str], bool],
        *,
        prefilter: Callable[[str], bool] | None = None,
    ) -> None:
        self.judge = judge
        self.prefilter = prefilter
        self._cache: dict[str, bool] = {}
        self.judge_calls: int = 0
        self.cache_hits: int = 0
        self.prefilter_skips: int = 0

    def _eval_text(self, text: str) -> bool:
        cached = self._cache.get(text)
        if cached is not None:
            self.cache_hits += 1
            return cached
        if self.prefilter is not None and not bool(self.prefilter(text)):
            self.prefilter_skips += 1
            self._cache[text] = False
            return False
        self.judge_calls += 1
        result = bool(self.judge(text))
        self._cache[text] = result
        return result

    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        if not candidate_ids:
            return []
        prefix_list = [int(i) for i in prefix_ids]
        out: list[bool] = []
        for cid in candidate_ids:
            text = decode_tokens(tokenizer, [*prefix_list, int(cid)])
            out.append(self._eval_text(text))
        return out


class FirstOccurrence(Event):
    """Wrapper that scores only positions before an event's first occurrence.

    Implements the indicator weight ``w(h) = 1`` if ``event`` has not occurred
    at any strictly earlier position in the response, and ``0`` thereafter
    (Appendix B.2).

    Args:
        event: Inner event to wrap.
    """

    def __init__(self, event: Event) -> None:
        self.event = event

    def occurred_in_prefix(
        self,
        prefix_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> bool:
        """Return True if the wrapped event occurred at any position in ``prefix_ids``."""
        ids = [int(i) for i in prefix_ids]
        for t in range(len(ids)):
            sub_prefix = ids[:t]
            if self.event.position_weight(sub_prefix, tokenizer=tokenizer) == 0.0:
                continue
            if self.event.match_candidates(sub_prefix, [ids[t]], tokenizer=tokenizer)[0]:
                return True
        return False

    def position_weight(
        self,
        prefix_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> float:
        if self.occurred_in_prefix(prefix_ids, tokenizer=tokenizer):
            return 0.0
        return self.event.position_weight(prefix_ids, tokenizer=tokenizer)

    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        if self.occurred_in_prefix(prefix_ids, tokenizer=tokenizer):
            return [False] * len(candidate_ids)
        return self.event.match_candidates(prefix_ids, candidate_ids, tokenizer=tokenizer)


class Where(Event):
    """Wrapper that scores only positions satisfying a condition on ``prefix_ids``.

    Implements a context-indicator weight ``w(h) = 1[condition(h)]`` composed
    with the wrapped event's own position weight (Appendix B.2).

    Args:
        condition: Predicate taking ``prefix_ids`` (response token ids so far)
            and returning True at positions to score.
        event: Inner event to wrap.
    """

    def __init__(
        self,
        condition: Callable[[Sequence[int]], bool],
        event: Event,
    ) -> None:
        self.condition = condition
        self.event = event

    def position_weight(
        self,
        prefix_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> float:
        if not bool(self.condition(prefix_ids)):
            return 0.0
        return self.event.position_weight(prefix_ids, tokenizer=tokenizer)

    def match_candidates(
        self,
        prefix_ids: Sequence[int],
        candidate_ids: Sequence[int],
        tokenizer: Any | None = None,
    ) -> list[bool]:
        if not bool(self.condition(prefix_ids)):
            return [False] * len(candidate_ids)
        return self.event.match_candidates(prefix_ids, candidate_ids, tokenizer=tokenizer)
