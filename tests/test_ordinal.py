"""The opt-in ordinal (earth mover's distance) loss for `score` rows."""
import pytest

torch = pytest.importorskip("torch")

from haruspex.train import _level_positions, ordinal_emd_loss  # noqa: E402

LEVELS = ["low", "medium", "high", "critical"]
POSITIONS = torch.arange(4)


def _logits_for(level: int, confidence: float = 8.0):
    logits = torch.zeros(4)
    logits[level] = confidence
    return logits


def test_zero_ish_when_confidently_correct():
    for gold in range(4):
        assert ordinal_emd_loss(_logits_for(gold), POSITIONS, gold, 4).item() < 1e-3


def test_farther_wrong_level_costs_more():
    losses = [ordinal_emd_loss(_logits_for(pred), POSITIONS, 0, 4).item() for pred in range(4)]
    assert losses[0] < losses[1] < losses[2] < losses[3]
    assert losses[3] == pytest.approx(1.0, abs=1e-3)   # normalized to [0, 1]


def test_symmetric_in_direction():
    up = ordinal_emd_loss(_logits_for(3), POSITIONS, 1, 4).item()
    down = ordinal_emd_loss(_logits_for(0), POSITIONS, 1, 4).item()
    assert up == pytest.approx(down * 2, rel=1e-3)  # 2 levels away vs 1 level away


def test_shuffled_and_subset_labels_use_original_positions():
    # prompt order [critical, low, high]; the medium level was dropped from the prompt.
    positions = torch.tensor([3, 0, 2])
    near = ordinal_emd_loss(torch.tensor([0.0, 0.0, 8.0]), positions, 3, 4)   # predicts high
    far = ordinal_emd_loss(torch.tensor([0.0, 8.0, 0.0]), positions, 3, 4)    # predicts low
    assert 0 < near.item() < far.item()


def test_gradient_flows_to_logits():
    logits = torch.zeros(4, requires_grad=True)
    ordinal_emd_loss(logits, POSITIONS, 3, 4).backward()
    assert logits.grad[3] < 0 < logits.grad[0]   # push probability toward the gold level


def test_level_positions_handles_names_synthetic_labels_and_unknowns():
    assert _level_positions(["critical", "low", "high"], LEVELS) == [3, 0, 2]
    assert _level_positions(["label 4", "label 1"], LEVELS) == [3, 0]
    assert _level_positions(["high [DESCRIPTION] bad"], LEVELS) == [2]
    assert _level_positions(["low", "yes"], LEVELS) is None
    assert _level_positions(["label 9"], LEVELS) is None
