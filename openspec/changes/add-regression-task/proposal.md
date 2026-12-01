# Proposal

## Why

La plateforme sait classer (binaire, multiclasse, multilabel) mais pas
prédire une valeur continue. Sur un tableau, c'est le prochain cas
pédagogique : même données et mêmes modèles, autre contrat (pas de
seuil, pas de probabilité, autre perte et autres métriques).

## What Changes

- Tâche `regression`. Le modèle renvoie une (ou plusieurs) valeur(s)
  continue(s). La tâche n'applique **aucune** activation : la sortie
  du modèle est déjà la prédiction. Perte par défaut `mse` ; `mae`
  est acceptée. Le seuil du module est ignoré.
- Cible de même forme que la sortie, finie (pas de NaN / Inf). Une
  forme différente ou une valeur non finie est refusée avant la perte.
- Métriques d'époque : `mae`, `rmse`, `r2`. Pas de justesse, pas
  d'AP, **pas de matrice de confusion**.
- Le module d'entraînement journalise les clefs de la tâche et
  n'envoie une image de confusion **que** si les métriques en
  exposent une. Ainsi classification et régression partagent le même
  `ClassificationModule` sans forcer une matrice 2×2 absurde.
- CSV de prédiction : `id`, `prediction` (une sortie) ou
  `prediction_k` (plusieurs). Aucune colonne `probability_*`.
- Groupe `conf/task/regression.yaml` (`name: regression`, `loss: mse`).
  Défaut toujours `binary`. Les YAML d'expérience utilisateur ne sont
  pas modifiés.
- Les tâches de classification et leurs CSV ne changent pas.

Hors périmètre : segmentation, `pos_weight`, quantile loss, Huber,
normalisation de la cible, module Lightning séparé nommé autrement.

## Capabilities

### New Capabilities

- `regression-task`: entraîner et mesurer une prédiction continue sur
  des sorties du modèle sans activation ni seuil.

### Modified Capabilities

Aucune : `openspec/specs/` est vide.

## Impact

- `ia_xp_plateform/task/regression.py`, métriques dédiées, factory.
- `ClassificationModule` : confusion optionnelle.
- `predict` : branche CSV sans probabilités pour la régression.
- `conf/task/regression.yaml`. Aucune dépendance nouvelle.
