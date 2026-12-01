"""Métriques de classification multilabel, indépendantes du module.

Chaque label est une décision binaire. Les scores publiés sont la
justesse de Hamming et la moyenne macro des labels. La matrice de
confusion reste une 2×2 micro, pour l'image TensorBoard.
"""

import torch


class MultilabelClassificationMetrics:
    """Hamming, précision/rappel/F1 macro, AP moyenne et MCC moyen."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Remet les compteurs à zéro pour une nouvelle époque."""
        self._true_positive: list[float] = []
        self._false_positive: list[float] = []
        self._false_negative: list[float] = []
        self._true_negative: list[float] = []
        self._correct = 0.0
        self._total = 0.0
        self._probabilities: list[torch.Tensor] = []
        self._targets: list[torch.Tensor] = []

    def update(
        self,
        probabilities: torch.Tensor,
        targets: torch.Tensor,
        threshold: float,
    ) -> None:
        """Ajoute un lot `(N, K)` aux compteurs de l'époque."""
        probabilities = probabilities.detach().cpu()
        targets = targets.detach().cpu()
        if probabilities.ndim != 2:
            raise ValueError(
                "Les métriques multilabel attendent des probabilités "
                f"(N, K) (reçu : {tuple(probabilities.shape)})."
            )
        if probabilities.shape != targets.shape:
            raise ValueError(
                "Les métriques multilabel attendent la même forme pour "
                f"les probabilités et la cible ({tuple(probabilities.shape)} "
                f"vs {tuple(targets.shape)})."
            )
        n_labels = probabilities.shape[1]
        self._ensure_labels(n_labels)
        predicted = probabilities >= threshold
        actual = targets == 1
        self._correct += float((predicted == actual).sum())
        self._total += float(targets.numel())
        for label in range(n_labels):
            pred = predicted[:, label]
            act = actual[:, label]
            self._true_positive[label] += float((pred & act).sum())
            self._false_positive[label] += float((pred & ~act).sum())
            self._false_negative[label] += float((~pred & act).sum())
            self._true_negative[label] += float((~pred & ~act).sum())
        self._probabilities.append(probabilities)
        self._targets.append(targets)

    def compute(self) -> dict[str, torch.Tensor]:
        """Métriques de l'époque : Hamming + moyennes sur les labels."""
        if not self._true_positive:
            zero = torch.tensor(0.0)
            return {
                "acc": zero,
                "precision": zero,
                "recall": zero,
                "f1": zero,
                "ap": zero,
                "mcc": zero,
            }
        precisions = []
        recalls = []
        f1s = []
        mccs = []
        for label in range(len(self._true_positive)):
            tp = self._true_positive[label]
            fp = self._false_positive[label]
            fn = self._false_negative[label]
            tn = self._true_negative[label]
            predicted_positive = tp + fp
            actual_positive = tp + fn
            f1_denominator = 2 * tp + fp + fn
            precisions.append(tp / predicted_positive if predicted_positive > 0 else 0.0)
            recalls.append(tp / actual_positive if actual_positive > 0 else 0.0)
            f1s.append(2 * tp / f1_denominator if f1_denominator > 0 else 0.0)
            mccs.append(self._label_mcc(tp, tn, fp, fn))
        accuracy = self._correct / self._total if self._total > 0 else 0.0
        return {
            "acc": torch.tensor(accuracy),
            "precision": torch.tensor(sum(precisions) / len(precisions)),
            "recall": torch.tensor(sum(recalls) / len(recalls)),
            "f1": torch.tensor(sum(f1s) / len(f1s)),
            "ap": torch.tensor(self._mean_average_precision()),
            "mcc": torch.tensor(sum(mccs) / len(mccs)),
        }

    def confusion_matrix(self) -> torch.Tensor:
        """Matrice 2×2 micro de l'époque."""
        if not self._true_positive:
            return torch.zeros(2, 2)
        true_positive = sum(self._true_positive)
        false_positive = sum(self._false_positive)
        false_negative = sum(self._false_negative)
        true_negative = sum(self._true_negative)
        return torch.tensor(
            [
                [true_negative, false_positive],
                [false_negative, true_positive],
            ]
        )

    def _ensure_labels(self, n_labels: int) -> None:
        if not self._true_positive:
            self._true_positive = [0.0] * n_labels
            self._false_positive = [0.0] * n_labels
            self._false_negative = [0.0] * n_labels
            self._true_negative = [0.0] * n_labels
            return
        if len(self._true_positive) != n_labels:
            raise ValueError(
                "Le nombre de labels a changé au milieu de l'époque "
                f"({len(self._true_positive)} puis {n_labels})."
            )

    def _mean_average_precision(self) -> float:
        if not self._probabilities:
            return 0.0
        scores = torch.cat(self._probabilities, dim=0)
        labels = torch.cat(self._targets, dim=0) == 1
        aps = [
            self._average_precision(scores[:, index], labels[:, index])
            for index in range(scores.shape[1])
        ]
        return float(sum(aps) / len(aps))

    @staticmethod
    def _average_precision(
        scores: torch.Tensor,
        labels: torch.Tensor,
    ) -> float:
        if not bool(labels.any()):
            return 0.0
        order = torch.argsort(scores, descending=True, stable=True)
        ranked_positive = labels[order]
        seen = ranked_positive.cumsum(dim=0)
        rank = torch.arange(1, ranked_positive.numel() + 1)
        return float((seen[ranked_positive] / rank[ranked_positive]).mean())

    @staticmethod
    def _label_mcc(
        true_positive: float,
        true_negative: float,
        false_positive: float,
        false_negative: float,
    ) -> float:
        denominator = (
            (true_positive + false_positive)
            * (true_positive + false_negative)
            * (true_negative + false_positive)
            * (true_negative + false_negative)
        )
        if denominator <= 0:
            return 0.0
        numerator = true_positive * true_negative - false_positive * false_negative
        return numerator / (denominator ** 0.5)
