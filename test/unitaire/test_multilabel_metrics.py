"""Tests des métriques multilabel."""

import torch

from ia_xp_plateform.metric.multilabel import MultilabelClassificationMetrics


def test_macro_scores_on_two_labels():
    metrics = MultilabelClassificationMetrics()
    # Prédictions [[1,0],[1,1]] et cibles [[1,0],[0,1]] via probs/seuil.
    probabilities = torch.tensor([[0.9, 0.1], [0.9, 0.9]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    metrics.update(probabilities, targets, threshold=0.5)
    scores = metrics.compute()

    assert torch.isclose(scores["acc"], torch.tensor(0.75))
    assert torch.isclose(scores["precision"], torch.tensor(0.75))
    assert torch.isclose(scores["recall"], torch.tensor(1.0))
    matrix = metrics.confusion_matrix()
    # Micro : VP=2 (label0 s0, label1 s1), VN=1 (label1 s0), FP=1 (label0 s1), FN=0
    assert torch.equal(matrix, torch.tensor([[1.0, 1.0], [0.0, 2.0]]))


def test_empty_epoch_returns_zeros():
    scores = MultilabelClassificationMetrics().compute()

    assert scores["acc"].item() == 0.0
    assert scores["f1"].item() == 0.0
    assert scores["ap"].item() == 0.0
    assert scores["mcc"].item() == 0.0


def test_reset_clears_the_epoch():
    metrics = MultilabelClassificationMetrics()
    metrics.update(
        torch.tensor([[0.9, 0.1]]),
        torch.tensor([[1.0, 0.0]]),
        threshold=0.5,
    )
    metrics.reset()

    assert metrics.compute()["acc"].item() == 0.0
    assert torch.equal(metrics.confusion_matrix(), torch.zeros(2, 2))
