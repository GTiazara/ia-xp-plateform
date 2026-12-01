"""Tâche de régression.

Le modèle renvoie déjà la valeur prédite. Cette tâche calcule la perte
et les métriques sans activation ni seuil. Elle refuse une cible que
la perte ne sait pas mesurer, avant d'appeler le critère.
"""

import torch
from torch import nn

from ia_xp_plateform.metric.regression import RegressionMetrics


class RegressionTask:
    """Identité, erreur moyenne, pas de seuil.

    `loss` est le nom de la perte : `mse` (défaut) ou `mae`.
    """

    def __init__(self, loss: str = "mse") -> None:
        """Choisit la perte de la tâche de régression.

        Parameters
        ----------
        loss : str, optional
            `mse` ou `mae`. Par défaut `mse`.

        Raises
        ------
        ValueError
            Si `loss` n'est ni `mse` ni `mae`.
        """
        known = ("mae", "mse")
        if loss not in known:
            raise ValueError(
                f"Perte inconnue pour la tâche de régression : '{loss}'. "
                f"Pertes disponibles : {', '.join(known)}."
            )
        self.loss_name = loss
        self.criterion = nn.MSELoss() if loss == "mse" else nn.L1Loss()

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Valeur prédite : la sortie du modèle, sans transformation.

        Le nom `probabilities` est celui attendu par le module
        d'entraînement. En régression ce n'est pas une probabilité.
        """
        return logits

    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Erreur moyenne entre la sortie et la cible.

        La forme doit être identique. Chaque cible doit être finie.
        """
        if logits.shape != targets.shape:
            raise ValueError(
                "La tâche de régression attend des logits et une cible de "
                f"même forme (logits {tuple(logits.shape)}, "
                f"cible {tuple(targets.shape)})."
            )
        if not bool(torch.isfinite(targets).all()):
            raise ValueError(
                "La tâche de régression attend une cible finie."
            )
        return self.criterion(logits, targets)

    def predict(self, logits: torch.Tensor, threshold: float) -> torch.Tensor:
        """Valeur prédite. Le seuil est ignoré."""
        del threshold
        return logits

    def new_metrics(self) -> RegressionMetrics:
        """Compteurs de régression d'une époque, encore vides."""
        return RegressionMetrics()

    def observe(
        self,
        metrics: RegressionMetrics,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        threshold: float,
    ) -> None:
        """Compte le lot. `probabilities` est la prédiction continue."""
        metrics.update(probabilities, targets, threshold)
