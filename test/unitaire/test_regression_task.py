"""Tests de la tâche de régression."""

import pytest
import torch

from ia_xp_plateform.task.regression import RegressionTask


def test_prediction_is_the_model_output():
    task = RegressionTask()
    logits = torch.tensor([[2.5]])

    assert torch.equal(task.probabilities(logits), logits)
    assert torch.equal(task.predict(logits, threshold=0.9), logits)


def test_mse_is_zero_when_outputs_match_targets():
    task = RegressionTask(loss="mse")
    values = torch.ones(2, 1)

    assert torch.isclose(task.loss(values, values), torch.tensor(0.0))


def test_mae_of_a_unit_gap_is_one():
    task = RegressionTask(loss="mae")
    loss = task.loss(torch.tensor([[2.0]]), torch.tensor([[1.0]]))

    assert torch.isclose(loss, torch.tensor(1.0))


def test_a_shape_mismatch_names_both_shapes():
    task = RegressionTask()
    with pytest.raises(ValueError, match=r"\(2, 1\).*?\(2, 2\)"):
        task.loss(torch.zeros(2, 1), torch.zeros(2, 2))


def test_a_non_finite_target_is_refused():
    task = RegressionTask()
    with pytest.raises(ValueError, match="finie"):
        task.loss(torch.zeros(1, 1), torch.tensor([[float("nan")]]))


def test_unknown_loss_cites_mae_and_mse():
    with pytest.raises(ValueError, match="mae") as error:
        RegressionTask(loss="bce")

    assert "mse" in str(error.value)
