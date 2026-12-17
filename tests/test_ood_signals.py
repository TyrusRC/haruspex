"""Tests for the escalation signals in ood.py (ensemble disagreement, kNN, Mahalanobis, AUROC)."""

import numpy as np
import pytest

from haruspex.ood import (auroc, ensemble_disagreement, fit_mahalanobis, knn_distance,
                          mahalanobis_distance)


def _members(*per_item):
    """per_item: list of lists of P(yes); returns [n_items, n_members, 2]."""
    p = np.array(per_item, dtype=float)
    return np.stack([p, 1 - p], axis=-1)


def test_agreeing_members_have_zero_disagreement():
    probs = _members([0.9, 0.9, 0.9])
    for kind in ("tv", "range", "var"):
        assert ensemble_disagreement(probs, kind)[0] == pytest.approx(0.0)


def test_disagreement_orders_items():
    probs = _members([0.9, 0.9, 0.9], [0.9, 0.5, 0.1])
    for kind in ("tv", "range", "var"):
        a, b = ensemble_disagreement(probs, kind)
        assert b > a


def test_tv_and_range_values():
    probs = _members([1.0, 0.0])
    assert ensemble_disagreement(probs, "tv")[0] == pytest.approx(1.0)
    assert ensemble_disagreement(probs, "range")[0] == pytest.approx(1.0)
    assert ensemble_disagreement(probs, "var")[0] == pytest.approx(0.25)


def test_single_member_and_bad_input():
    assert ensemble_disagreement(_members([0.7]), "tv")[0] == 0.0
    with pytest.raises(ValueError):
        ensemble_disagreement(np.zeros((3, 2)))
    with pytest.raises(ValueError):
        ensemble_disagreement(_members([0.5, 0.5]), "nope")


def test_knn_distance_far_is_larger():
    rng = np.random.default_rng(0)
    train = rng.normal(size=(50, 8)) + np.array([5.0] + [0.0] * 7)
    near = train[:3] + 0.01
    far = -np.tile(np.array([5.0] + [0.0] * 7), (3, 1))
    assert knn_distance(train, far, k=3).min() > knn_distance(train, near, k=3).max()


def test_knn_distance_self_is_zero_and_k_clamped():
    train = np.eye(4)
    assert knn_distance(train, train, k=1) == pytest.approx(np.zeros(4), abs=1e-9)
    assert knn_distance(train, train[:1], k=99).shape == (1,)


def test_mahalanobis_far_is_larger():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(200, 4))
    mean, prec = fit_mahalanobis(train)
    d = mahalanobis_distance(np.array([[0.0] * 4, [6.0] * 4]), mean, prec)
    assert d[1] > 5 * d[0]


def test_mahalanobis_handles_fewer_rows_than_dims():
    train = np.random.default_rng(2).normal(size=(5, 20))
    mean, prec = fit_mahalanobis(train)
    assert np.isfinite(mahalanobis_distance(train, mean, prec)).all()


def test_auroc_known_values():
    assert auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert np.isnan(auroc([0.1, 0.2], [1, 1]))
