"""Métriques de régression, indépendantes du module.

Pas de matrice de confusion : une prédiction continue n'a pas de
classes. On accumule l'erreur absolue, l'erreur quadratique et les
sommes utiles au coefficient de détermination.
"""

import torch


class RegressionMetrics:
    """`mae`, `rmse` et `r2` sur toute l'époque."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Remet les accumulateurs à zéro pour une nouvelle époque."""
        self._absolute = 0.0
        self._squared = 0.0
        self._total = 0.0
        self._sum_targets = 0.0
        self._sum_squared_targets = 0.0
        self._sum_squared_error = 0.0

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        threshold: float,
    ) -> None:
        """Ajoute un lot. `threshold` est ignoré (même signature)."""
        del threshold
        predictions = predictions.detach().cpu().reshape(-1).float()
        targets = targets.detach().cpu().reshape(-1).float()
        error = predictions - targets
        self._absolute += float(error.abs().sum())
        self._squared += float((error * error).sum())
        self._sum_squared_error += float((error * error).sum())
        self._sum_targets += float(targets.sum())
        self._sum_squared_targets += float((targets * targets).sum())
        self._total += float(targets.numel())

    def compute(self) -> dict[str, torch.Tensor]:
        """Métriques de l'époque en cours."""
        if self._total <= 0:
            zero = torch.tensor(0.0)
            return {"mae": zero, "rmse": zero, "r2": zero}
        mae = self._absolute / self._total
        rmse = (self._squared / self._total) ** 0.5
        mean_target = self._sum_targets / self._total
        # Σ (y - ȳ)² = Σ y² - n ȳ²
        total_variance = self._sum_squared_targets - self._total * mean_target * mean_target
        if total_variance <= 0:
            r2 = 0.0
        else:
            r2 = 1.0 - self._sum_squared_error / total_variance
        return {
            "mae": torch.tensor(mae),
            "rmse": torch.tensor(rmse),
            "r2": torch.tensor(r2),
        }
