"""Tests de la factory de tâches."""

import pytest

from ia_xp_plateform.factory import TASKS, create_task
from ia_xp_plateform.task.binary import BinaryTask
from ia_xp_plateform.task.multiclass import MulticlassTask
from ia_xp_plateform.task.multilabel import MultilabelTask
from ia_xp_plateform.task.regression import RegressionTask


def test_all_tasks_are_registered_with_their_default_loss():
    assert set(TASKS) == {"binary", "multiclass", "multilabel", "regression"}
    binary = create_task("binary")
    multiclass = create_task("multiclass")
    multilabel = create_task("multilabel")
    regression = create_task("regression")

    assert isinstance(binary, BinaryTask)
    assert binary.loss_name == "bce"
    assert isinstance(multiclass, MulticlassTask)
    assert multiclass.loss_name == "cross_entropy"
    assert isinstance(multilabel, MultilabelTask)
    assert multilabel.loss_name == "bce"
    assert isinstance(regression, RegressionTask)
    assert regression.loss_name == "mse"


def test_an_unknown_task_names_all_registered_tasks():
    with pytest.raises(ValueError, match="binary") as error:
        create_task("inconnu")

    message = str(error.value)
    assert "multiclass" in message
    assert "multilabel" in message
    assert "regression" in message


def test_an_unknown_loss_names_the_accepted_one():
    with pytest.raises(ValueError, match="bce"):
        create_task("binary", loss="mse")
    with pytest.raises(ValueError, match="cross_entropy"):
        create_task("multiclass", loss="bce")
    with pytest.raises(ValueError, match="bce"):
        create_task("multilabel", loss="cross_entropy")
    with pytest.raises(ValueError, match="mse"):
        create_task("regression", loss="bce")
