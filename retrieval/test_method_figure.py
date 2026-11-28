import pytest

from retrieval.method_figure import draw, example


def test_worked_example_in_the_figure():
    values = example()
    assert values["naive"] == pytest.approx([0.45, 0.30])  # naive ranks B below A
    assert values["true"] == pytest.approx([0.45, 0.60])
    assert values["PBM"] == pytest.approx([0.45, 0.60])  # the correction recovers it


def test_figure_is_written_and_reproducible(tmp_path):
    first = draw(str(tmp_path / "a"))
    second = draw(str(tmp_path / "b"))
    for a, b in zip(first, second):
        with open(a, "rb") as x, open(b, "rb") as y:
            assert x.read() == y.read()
