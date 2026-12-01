"""Tâche de classification multilabel.

Le modèle renvoie un logit par label. Cette tâche en fait une
probabilité, une perte et une décision 0/1 par label. Elle refuse une
cible que la perte ne sait pas mesurer, avant d'appeler le critère.
"""

import torch
from torch import nn

from ia_xp_plateform.metric.multilabel import MultilabelClassificationMetrics


class MultilabelTask:
    """Sigmoïde par label, entropie croisée binaire et seuil.

    `loss` est le nom de la perte. Seule `bce` existe : l'entropie
    croisée binaire calculée sur les logits. Le nombre de labels est le
    nombre de logits (`K >= 2`).
    """

    def __init__(self, loss: str = "bce") -> None:
        """Choisit la perte de la tâche multilabel.

        Parameters
        ----------
        loss : str, optional
            Nom de la perte. Seule `bce` est acceptée. Par défaut `bce`.

        Raises
        ------
        ValueError
            Si `loss` n'est pas `bce`.
        """
        if loss != "bce":
            raise ValueError(
                f"Perte inconnue pour la tâche multilabel : '{loss}'. "
                "Pertes disponibles : bce."
            )
        self.loss_name = loss
        self.criterion = nn.BCEWithLogitsLoss()

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """Probabilité de chaque label, une sigmoïde par logit."""
        return torch.sigmoid(logits)

    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Entropie croisée binaire des logits et de la cible.

        Les logits et la cible ont la forme `(N, K)` avec `K >= 2`.
        Chaque cible est dans `[0, 1]`. Sinon une `ValueError` est levée.
        """
        self._require_batch(logits, targets)
        return self.criterion(logits, targets)

    def predict(self, logits: torch.Tensor, threshold: float) -> torch.Tensor:
        """Classe 1 par label si la probabilité atteint le seuil."""
        return (self.probabilities(logits) >= threshold).long()

    def new_metrics(self) -> MultilabelClassificationMetrics:
        """Compteurs multilabel d'une époque, encore vides."""
        return MultilabelClassificationMetrics()

    def observe(
        self,
        metrics: MultilabelClassificationMetrics,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        threshold: float,
    ) -> None:
        """Compte le lot au seuil reçu."""
        metrics.update(probabilities, targets, threshold)

    def _require_batch(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        if logits.ndim != 2 or logits.shape[1] < 2:
            received = int(logits.shape[-1]) if logits.ndim > 0 else 0
            raise ValueError(
                "La tâche multilabel attend au moins 2 logits "
                f"(reçu : {received})."
            )
        if logits.shape != targets.shape:
            raise ValueError(
                "La tâche multilabel attend des logits et une cible de même "
                f"forme (logits {tuple(logits.shape)}, "
                f"cible {tuple(targets.shape)})."
            )
        outside = (targets < 0) | (targets > 1)
        if bool(outside.any()):
            raise ValueError(
                "La tâche multilabel attend une cible dans [0, 1]."
            )
