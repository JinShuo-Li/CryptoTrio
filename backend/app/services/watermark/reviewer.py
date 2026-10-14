"""Review proposed edits; secret keys are never included in model requests."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Proposal:
    candidate_id: str
    start: int
    end: int
    source: str
    target: str
    group_id: str


class ReviewError(Exception):
    """A failed or malformed review causes the sentence's edits to be skipped."""


class Reviewer(Protocol):
    name: str

    def approve(self, sentence: str, proposals: list[Proposal]) -> set[str]: ...


class MechanicalReviewer:
    """Offline baseline: accepts every proposed edit without semantic review."""

    name = "mechanical"

    def approve(self, sentence: str, proposals: list[Proposal]) -> set[str]:
        return {proposal.candidate_id for proposal in proposals}
