import pytest

from mini2sim.logs.segment import segment_flight

from ._gen import DragTruth


@pytest.fixture(scope="module")
def truth():
    return DragTruth()


def segs_of(df):
    return segment_flight(df)
