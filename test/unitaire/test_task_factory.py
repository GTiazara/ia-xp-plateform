"""Tests de la factory de tâches."""

import pytest

from ia_xp_plateform.factory import TASKS, create_task
from ia_xp_plateform.task.binary import BinaryTask
from ia_xp_plateform.task.multiclass import MulticlassTask
from ia_xp_plateform.task.multilabel import MultilabelTask


def test_binary_multiclass_and_multilabel_are_registered():
    assert set(TASKS) == {"binary", "multiclass", "multilabel"}
    binary = create_task("binary")
    multiclass = create_task("multiclass")
    multilabel = create_task("multilabel")

    assert isinstance(binary, BinaryTask)
    assert binary.loss_name == "bce"
    assert isinstance(multiclass, MulticlassTask)
    assert multiclass.loss_name == "cross_entropy"
    assert isinstance(multilabel, MultilabelTask)
    assert multilabel.loss_name == "bce"


def test_an_unknown_task_names_all_registered_tasks():
    with pytest.raises(ValueError, match="binary") as error:
        create_task("inconnu")

    message = str(error.value)
    assert "multiclass" in message
    assert "multilabel" in message


def test_an_unknown_loss_names_the_accepted_one():
    with pytest.raises(ValueError, match="bce"):
        create_task("binary", loss="mse")
    with pytest.raises(ValueError, match="cross_entropy"):
        create_task("multiclass", loss="bce")
    with pytest.raises(ValueError, match="bce"):
        create_task("multilabel", loss="cross_entropy")
