# Design

## Context

Voir proposal.md. Les tâches de classification partagent
`probabilities` / `predict` / `loss` / `new_metrics` / `observe`.
`ClassificationModule` appelle toujours `confusion_matrix()` puis
envoie des figures TensorBoard. Le CSV de `predict` suppose des
probabilités. La régression doit réutiliser data + modèles sans
inventer une deuxième pile Lightning, tout en restant lisible pour
un lecteur débutant : « la tâche change le sens de la sortie ».

## Goals / Non-Goals

**Goals:**

- Une `RegressionTask` claire : pas d'activation, MSE/MAE, seuil ignoré.
- Métriques `mae` / `rmse` / `r2` sans matrice de confusion.
- Un seul module Lightning : il saute la confusion si absente.
- CSV sans faux « probability ».

**Non-Goals:**

- Renommer `ClassificationModule` (dette de nom acceptée, documentée).
- Huber, quantile, normalisation de `y`.
- Toucher aux YAML d'expérience utilisateur.

## Decisions

1. **Même surface que les autres tâches.** `probabilities(logits)`
   renvoie `logits` (identité). Le nom reste pour le module existant ;
   la docstring dit « valeur prédite ». `predict` ignore le seuil et
   renvoie la même tenseur. C'est pédagogique : on voit que la
   régression n'ajoute aucune transformation.

2. **Un module, confusion optionnelle.**
   `_log_confusion_matrix` ne fait rien si
   `not hasattr(metrics, "confusion_matrix")`. Les métriques de
   classification gardent la méthode. Alternative écartée : un
   `RegressionModule` jumeau — double le code pédagogique du Trainer
   pour peu de gain une fois la tâche bien nommée.

3. **Pertes.** `nn.MSELoss` / `nn.L1Loss`. Inconnu cite `mae, mse`
   (tri alphabétique comme les factories).

4. **CSV.** `prediction_frame` gagne un mode régression (paramètre
   `regression: bool = False`) : une colonne → `prediction` ; plusieurs
   → `prediction_k`. `run_predict` détecte `isinstance(..., RegressionTask)`.

5. **Tests.** Unitaire tâche + métriques + factory + module (forward =
   identité, pas d'appel confusion). Intégration : MLP 1 sortie, cible
   continue, 1 époque, CSV `id`/`prediction`.

## Risks / Trade-offs

- [Nom `probabilities` en régression] → docstring + README ; pas de
  refactor massif du module.
- [Nom `ClassificationModule`] → README précise qu'il entraîne aussi
  la régression via la tâche.
- [R² sur cible constante] → convention `0`, documentée dans la spec.

## Migration Plan

Aucun.
