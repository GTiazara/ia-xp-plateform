# Proposal

## Why

Le MLP empile des couches sans chemin de secours : plus on approfondit,
plus le gradient risque de s'atténuer. Un MLP résiduel montre, sur le
même contrat tabulaire, l'idée des connexions résiduelles avant de
passer aux encodeurs d'images (Unet / SMP).

## What Changes

- Modèle `ResidualMLP` (`name: residual_mlp`) : projection vers
  `hidden_features`, puis `hidden_layers` blocs résiduels
  (Linear → ReLU → Linear + skip → ReLU), puis une tête linéaire vers
  `output_features` logits. Pas de sigmoïde dans le modèle.
- Même hyperparamètres que le MLP : `input_features`,
  `output_features`, `hidden_features`, `hidden_layers` (≥ 1).
- Groupe `conf/model/residual_mlp.yaml`. La configuration par défaut
  et les expériences utilisateur (`train_mlp`, etc.) ne sont pas
  modifiées.
- Le MLP et le perceptron existants ne changent pas.

Hors périmètre : BatchNorm, Dropout, PreAct ResNet, TabNet,
transformers, segmentation, SMP.

## Capabilities

### New Capabilities

- `residual-mlp`: un `BaseModel` tabulaire à blocs résiduels, selectable
  par la factory comme le MLP.

### Modified Capabilities

Aucune : `openspec/specs/` est vide.

## Impact

- `ia_xp_plateform/models/residual_mlp.py`, factory, conf, README,
  tests unitaires et un fit d'intégration court. Aucune dépendance
  nouvelle.
