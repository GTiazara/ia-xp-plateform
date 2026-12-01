# Design

## Context

Voir proposal.md. `BinaryTask` fait déjà sigmoïde + `BCEWithLogitsLoss`
sur une forme quelconque `(N, *)`, et `prediction_frame` écrit déjà
`probability_k` / `prediction_k` quand classes et probabilités ont le
même nombre de colonnes. `BinaryClassificationMetrics` aplatit tout :
c'est du micro. `target_columns` accepte déjà une liste. Il manque une
tâche nommée, une exigence `K >= 2`, et des métriques macro par label.

## Goals / Non-Goals

**Goals:**

- `MultilabelTask` à côté de `BinaryTask` / `MulticlassTask`, même
  surface (`probabilities`, `loss`, `predict`, `new_metrics`, `observe`).
- Métriques macro + `ap` / `mcc` moyens, matrice micro 2×2 pour le module.
- Config Hydra `task/multilabel.yaml` sans toucher aux expériences
  utilisateur.

**Non-Goals:**

- Changer le comportement de `BinaryTask` multi-sorties.
- `pos_weight`, seuils par label, segmentation.
- Nouveau format CSV.

## Decisions

1. **Tâche dédiée, pas un mode de BinaryTask.** Pédagogiquement clair :
   binaire = un label (ou micro aplati), multilabel = K labels macro.
   `loss` unique : `bce`. Inconnu cite `bce`. `K < 2` refuse en nommant
   le nombre reçu.

2. **Métriques.** `MultilabelClassificationMetrics` stocke par label les
   TP/FP/FN/correct/total et les scores pour l'AP. `acc` = Hamming.
   Macro P/R/F1. `ap` = moyenne des AP par label (label sans positif →
   0). `mcc` = moyenne des MCC 2×2 par label. `confusion_matrix()` =
   somme micro 2×2 pour `_log_confusion_matrix`.

3. **Wiring.** `TASKS["multilabel"]`, types union mis à jour dans
   module / predictor / `build_task`. Pas de changement de
   `prediction_frame`. Override de test Hydra : si un jour
   `train_mlp` pointe multilabel, forcer `task=binary` sur le sample
   binaire — aujourd'hui `train_mlp` est multiclass, rien à changer.

4. **Données de test.** Tableau synthétique à 2 colonnes cibles 0/1,
   `output_features=2`, une époque. Vérifier `val_f1` / `val_ap` /
   `val_mcc` et le CSV à quatre colonnes de score/décision.

## Risks / Trade-offs

- [Binary multi-sortie vs multilabel] → les deux coexistent ; le README
  dit quand choisir multilabel (métriques macro).
- [Cible soft et métriques] → `update` traite `target == 1` comme
  positif, comme la binaire ; soft 0.3 compte comme négatif pour les
  comptes au seuil, mais entre dans la perte.
- [Matrice micro seule] → pas une matrice par label ; suffisant pour
  TensorBoard sans changer le module.

## Migration Plan

Aucun. Checkpoints : la sigmoïde n'est pas un poids.
