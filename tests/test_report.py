import pytest

from benchmarks.report import identifiers, measured
from benchmarks.sweep import LABELS, VIEWS, jobs, scenes


def test_sampling_plan():
    plan = list(jobs())
    assert len(plan) == 66
    assert len(set(scenes())) == 48
    for n in VIEWS:
        for variant in LABELS:
            keys = [
                s
                for views, method, _, subset in plan
                if views == n and method == variant
                for s in subset
            ]
            assert sorted(keys) == scenes()


def test_paired_ids_and_shape_warmup():
    first = dict(
        dataset="D",
        scene="a",
        images=["a", "b"],
        size_hw=[4, 4],
        loop_seconds=2,
    )
    assert identifiers([first]) != identifiers([dict(first, images=["b", "a"])])
    records = [
        first,
        dict(first, loop_seconds=1.2),
        dict(first, size_hw=[6, 4]),
        dict(first, loop_seconds=1.4),
    ]
    assert list(measured(records)) == pytest.approx([1.2, 1.4])
