import random

from privaite.pii.engine import _coverage
from privaite.pii.entity import PIIEntity


def test_coverage_matches_linear_scan():
    rng = random.Random(7)
    for _ in range(200):
        entities = []
        for _ in range(rng.randint(0, 25)):
            start = rng.randint(0, 60)
            entities.append(PIIEntity("SECRET", "x", start, start + rng.randint(1, 20), 1.0, "t"))
        covers = _coverage(entities)
        for start in range(0, 70):
            for end in range(start + 1, 85):
                assert covers(start, end) == any(
                    e.start <= start and end <= e.end for e in entities
                )


def test_coverage_of_nothing_covers_nothing():
    assert not _coverage([])(0, 1)
