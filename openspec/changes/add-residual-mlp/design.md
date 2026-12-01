# Design

## Context

Voir proposal.md. `MLP` empile `Linear-ReLU` puis une tête. La factory
et `model_kwargs` passent déjà `hidden_features` / `hidden_layers`.
Aucun BatchNorm dans le projet.

## Goals / Non-Goals

**Goals:**

- Un modèle lisible : stem → blocs résiduels → tête.
- Mêmes arguments que le MLP pour rester interchangeable en conf.

**Non-Goals:**

- Modifier le MLP existant.
- Normes, dropout, attention.
- Changer les expériences `train_*` de l'utilisateur.

## Decisions

1. **Bloc.** `Linear(w,w) → ReLU → Linear(w,w)` puis `ReLU(y + x)`.
   Pédagogique : le skip est visible dans `forward`.

2. **Stem.** `Linear(input, hidden) → ReLU` pour aligner la largeur
   avant les skips (l'addition exige la même forme).

3. **Tête.** `Linear(hidden, output)` sans activation — logits pour
   toutes les tâches.

4. **Nom de factory.** `residual_mlp` + fichier
   `conf/model/residual_mlp.yaml` (`input_features: null` comme le MLP).

5. **Tests.** Unitaire formes / skip à poids nuls / factory. Intégration :
   un fit court (1 époque) sur le sample binaire avec
   `create_model("residual_mlp", ...)`.

## Risks / Trade-offs

- [Plus de paramètres que le MLP à même largeur] → attendu : deux
  linéaires par bloc ; documenté dans le README.
- [Stem obligatoire même si input == hidden] → simplifie le code ;
  une Linear carrée reste correcte.

## Migration Plan

Aucun.
