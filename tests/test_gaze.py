from dataclasses import dataclass

from vector_buddha.gaze import Attention, Gaze, next_gaze

ATTENTION = Attention(min_elements=10, settled_sim=0.95, patience=3, max_inward=5)


@dataclass(frozen=True)
class S:
    gaze: Gaze = Gaze.INWARD
    ok: bool = True
    elements: int | None = 50
    sim_prev: float | None = 0.7


def test_opens_by_looking_out() -> None:
    assert next_gaze([], ATTENTION) == (Gaze.OUTWARD, "opening")


def test_contemplates_a_lively_drawing() -> None:
    assert next_gaze([S(Gaze.OUTWARD), S()], ATTENTION) == (
        Gaze.INWARD,
        "contemplating",
    )


def test_looks_up_when_the_drawing_fades() -> None:
    assert next_gaze([S(), S(elements=4)], ATTENTION) == (Gaze.OUTWARD, "faded")


def test_looks_up_after_a_failed_drawing() -> None:
    assert next_gaze([S(), S(ok=False, elements=None)], ATTENTION)[1] == "lost"


def test_looks_up_once_settled_for_patience_steps() -> None:
    two = [S(sim_prev=0.5), S(sim_prev=0.97), S(sim_prev=0.98)]
    assert next_gaze(two, ATTENTION)[0] is Gaze.INWARD
    assert next_gaze([*two, S(sim_prev=0.99)], ATTENTION) == (Gaze.OUTWARD, "settled")


def test_looks_up_when_restless() -> None:
    history = [S(Gaze.OUTWARD)] + [S()] * 5
    assert next_gaze(history, ATTENTION) == (Gaze.OUTWARD, "restless")
    assert next_gaze(history[:-1], ATTENTION)[0] is Gaze.INWARD
