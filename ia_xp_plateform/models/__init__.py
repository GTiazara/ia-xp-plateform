"""Modèles : `BaseModel` (contrat commun) et ses implémentations."""

from ia_xp_plateform.models.base import BaseModel
from ia_xp_plateform.models.mlp import MLP
from ia_xp_plateform.models.perceptron import Perceptron
from ia_xp_plateform.models.residual_mlp import ResidualMLP

__all__ = ["BaseModel", "MLP", "Perceptron", "ResidualMLP"]
