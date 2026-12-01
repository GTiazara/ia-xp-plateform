"""Tests de la tâche multilabel."""

import math

import pytest
import torch

from ia_xp_plateform.task.multilabel import MultilabelTask


def test_equal_logits_give_half_and_log_two_loss():
    task = MultilabelTask()
    logits = torch.zeros(1, 2)
    targets = torch.zeros(1, 2)

    probabilities = task.probabilities(logits)
    loss = task.loss(logits, targets)

    assert torch.allclose(probabilities, torch.full((1, 2), 0.5))
    assert torch.isclose(loss, torch.tensor(math.log(2)))


def test_threshold_decides_each_label():
    task = MultilabelTask()
    logits = torch.logit(torch.tensor([[0.2, 0.8]]))

    classes = task.predict(logits, threshold=0.5)

    assert torch.equal(classes, torch.tensor([[0, 1]]))


def test_saturated_logit_keeps_a_finite_loss():
    task = MultilabelTask()
    logits = torch.tensor([[80.0, 0.0]])
    targets = torch.tensor([[0.0, 0.0]])

    loss = task.loss(logits, targets)

    assert torch.isfinite(loss)
    assert float(loss) > 0


def test_soft_target_is_accepted():
    task = MultilabelTask()
    logits = torch.zeros(1, 2)
    targets = torch.tensor([[0.3, 0.0]])

    loss = task.loss(logits, targets)

    assert torch.isfinite(loss)


def test_a_single_logit_is_refused():
    task = MultilabelTask()
    with pytest.raises(ValueError, match="1"):
        task.loss(torch.zeros(2, 1), torch.zeros(2, 1))


def test_a_shape_mismatch_names_both_shapes():
    task = MultilabelTask()
    with pytest.raises(ValueError, match=r"\(2, 3\).*?\(2, 1\)"):
        task.loss(torch.zeros(2, 3), torch.zeros(2, 1))


def test_a_target_outside_unit_interval_is_refused():
    task = MultilabelTask()
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        task.loss(torch.zeros(1, 2), torch.tensor([[1.5, 0.0]]))


def test_unknown_loss_cites_bce():
    with pytest.raises(ValueError, match="bce"):
        MultilabelTask(loss="cross_entropy")
