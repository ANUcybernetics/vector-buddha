"""Where the Buddha looks next: at its own drawing, or out at the room.

A homeostat over the loop's own measurements. Inward is the default; the gaze
turns outward when the drawing has faded (too few elements), settled (barely
changing for `patience` steps) or held the inward gaze for `max_inward` steps,
and after a failed generation. The outward look brings the room and its
visitors back in, then contemplation resumes on that.
"""

from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class Gaze(StrEnum):
    INWARD = "inward"
    OUTWARD = "outward"


class Attention(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    min_elements: int = Field(25, ge=0, description="fewer means the drawing has faded")
    settled_sim: float = Field(
        0.95, description="SSIM to the previous drawing that counts as unchanged"
    )
    patience: int = Field(3, ge=1, description="unchanged steps before looking up")
    max_inward: int = Field(24, ge=1, description="longest run of inward steps")


class Observed(Protocol):
    """What the policy reads from each past step."""

    @property
    def gaze(self) -> Gaze: ...
    @property
    def ok(self) -> bool: ...
    @property
    def elements(self) -> int | None: ...
    @property
    def sim_prev(self) -> float | None: ...


def next_gaze(history: Sequence[Observed], attention: Attention) -> tuple[Gaze, str]:
    """The next gaze and the reason for it."""
    if not history:
        return Gaze.OUTWARD, "opening"
    last = history[-1]
    if not last.ok:
        return Gaze.OUTWARD, "lost"
    if (last.elements or 0) < attention.min_elements:
        return Gaze.OUTWARD, "faded"
    recent = history[-attention.patience :]
    if len(recent) == attention.patience and all(
        s.ok and s.sim_prev is not None and s.sim_prev >= attention.settled_sim
        for s in recent
    ):
        return Gaze.OUTWARD, "settled"
    inward = 0
    for step in reversed(history):
        if step.gaze != Gaze.INWARD:
            break
        inward += 1
    if inward >= attention.max_inward:
        return Gaze.OUTWARD, "restless"
    return Gaze.INWARD, "contemplating"
