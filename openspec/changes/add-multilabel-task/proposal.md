# Proposal

## Why

Une ligne peut activer plusieurs labels à la fois (plusieurs colonnes
0/1). La tâche binaire accepte déjà une forme `(N, K)`, mais elle
aplati les compteurs : précision et F1 ne disent plus ce qui se passe
par label. La tâche multiclasse refuse ce cas : elle attend un seul
indice. Il faut une tâche qui traite chaque sortie comme une décision
binaire indépendante, avec des métriques macro sur les labels.

## What Changes

- Tâche `multilabel`. Le modèle renvoie `K` logits (`K >= 2`). La tâche
  applique une sigmoïde par logit, `BCEWithLogitsLoss`, et le seuil du
  module sur chaque label. La cible a la même forme `(N, K)` et des
  valeurs dans `[0, 1]` (cibles souples acceptées, comme en binaire).
- Une forme différente, une valeur hors de `[0, 1]`, ou moins de deux
  logits, est refusée avant la perte.
- Métriques d'époque : justesse de Hamming (`acc`), précision / rappel /
  F1 **macro** sur les `K` labels (label absent → 0), average precision
  moyenne (`ap`), MCC moyen des labels (`mcc`). Matrice de confusion
  micro 2×2 (tous les labels aplatis) pour TensorBoard.
- CSV de prédiction : déjà prévu — `probability_k` et `prediction_k`
  quand il y a autant de classes que de probabilités. Pas de changement
  de format.
- Groupe `conf/task/multilabel.yaml` (`name: multilabel`, `loss: bce`).
  La configuration par défaut reste `binary`. `conf/train_mlp.yaml` et
  les autres expériences ne sont pas modifiées.
- Les tâches `binary` et `multiclass`, leurs métriques et leurs CSV ne
  changent pas.

Hors périmètre : segmentation, régression, pondération par label
(`pos_weight`), asl, focal, seuil appris par label, one-hot multiclasse.

## Capabilities

### New Capabilities

- `multilabel-task`: entraîner et mesurer une classification où chaque
  ligne a `K` labels indépendants 0/1 (ou souples), `K` étant le nombre
  de logits.

### Modified Capabilities

Aucune : `openspec/specs/` est vide.

## Impact

- `ia_xp_plateform/task/multilabel.py`, métriques dédiées, enregistrement
  dans `create_task`.
- `ClassificationModule` / `Predictor` / `build_task` acceptent la
  nouvelle tâche. Les colonnes cibles multiples existent déjà
  (`target_columns` en liste).
- `conf/task/multilabel.yaml`. Aucune dépendance nouvelle.
