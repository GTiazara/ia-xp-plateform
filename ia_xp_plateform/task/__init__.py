"""Tâches : perte, probabilité et décision à partir des logits d'un modèle."""

from ia_xp_plateform.task.binary import BinaryTask
from ia_xp_plateform.task.multiclass import MulticlassTask
from ia_xp_plateform.task.multilabel import MultilabelTask
from ia_xp_plateform.task.regression import RegressionTask

__all__ = ["BinaryTask", "MulticlassTask", "MultilabelTask", "RegressionTask"]
