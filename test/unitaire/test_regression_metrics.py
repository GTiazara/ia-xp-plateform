"""Tests des métriques de régression."""

import torch

from ia_xp_plateform.metric.regression import RegressionMetrics


def test_perfect_predictions_give_unit_r2():
    metrics = RegressionMetrics()
    values = torch.tensor([[1.0], [2.0], [3.0]])
    metrics.update(values, values, threshold=0.5)
    scores = metrics.compute()

    assert torch.isclose(scores["mae"], torch.tensor(0.0))
    assert torch.isclose(scores["rmse"], torch.tensor(0.0))
    assert torch.isclose(scores["r2"], torch.tensor(1.0))
    assert not hasattr(metrics, "confusion_matrix")


def test_constant_targets_give_zero_r2():
    metrics = RegressionMetrics()
    metrics.update(
        torch.tensor([[3.0], [3.0]]),
        torch.tensor([[3.0], [3.0]]),
        threshold=0.5,
    )

    assert metrics.compute()["r2"].item() == 0.0


def test_empty_epoch_returns_zeros():
    scores = RegressionMetrics().compute()

    assert scores["mae"].item() == 0.0
    assert scores["rmse"].item() == 0.0
    assert scores["r2"].item() == 0.0
