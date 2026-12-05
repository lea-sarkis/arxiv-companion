"""Tests for the core of the recommender. Run with:  python -m pytest -v"""

import numpy as np

from src.recommend import score_multi_center, top_k


def unit(x: float, y: float) -> list[float]:
    """A 2-D vector of norm 1 pointing in the direction (x, y)."""
    v = np.array([x, y], dtype=float)
    return list(v / np.linalg.norm(v))


# Two seeds: one along the x axis, one along the y axis.
SEEDS = np.array([unit(1, 0), unit(0, 1)])

# Four candidate papers.
PAPERS = np.array(
    [
        unit(1, 0),    # 0: identical to seed 0            -> score 1,       nearest 0
        unit(1, 1),    # 1: halfway between both seeds     -> score cos 45°, nearest 0 or 1
        unit(0, 1),    # 2: identical to seed 1            -> score 1,       nearest 1
        unit(-1, 0.2), # 3: points away from seed 0, slightly towards seed 1
    ]
)


def test_scores_are_max_cosine():
    scores, _ = score_multi_center(PAPERS, SEEDS)
    expected = np.array([1.0, np.sqrt(2) / 2, 1.0, unit(-1, 0.2)[1]])
    assert scores.shape == (4,)
    assert np.allclose(scores, expected)


def test_nearest_seed():
    _, nearest = score_multi_center(PAPERS, SEEDS)
    assert nearest.shape == (4,)
    assert nearest[0] == 0
    assert nearest[1] in (0, 1)  # a tie: either seed is acceptable
    assert nearest[2] == 1
    assert nearest[3] == 1  # its only positive cosine is with seed 1


def test_top_k_orders_best_first():
    scores = np.array([0.2, 0.9, 0.5, 0.7])
    assert list(top_k(scores, 3, exclude=set())) == [1, 3, 2]


def test_top_k_skips_excluded():
    scores = np.array([0.2, 0.9, 0.5, 0.7])
    assert list(top_k(scores, 2, exclude={1})) == [3, 2]


def test_top_k_when_k_is_too_large():
    scores = np.array([0.2, 0.9, 0.5])
    assert list(top_k(scores, 10, exclude={0})) == [1, 2]
