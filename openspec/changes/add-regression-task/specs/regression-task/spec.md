# Spec Delta

## Purpose

Entraîner et mesurer une prédiction continue : la sortie du modèle est la valeur prédite, sans activation ni seuil, avec une erreur moyenne et un coefficient de détermination.

## ADDED Requirements

### Requirement: La prédiction est la sortie du modèle
La valeur publiée SHALL être égale aux logits du modèle. Aucune sigmoïde ni softmax SHALL être appliquée. Le seuil du module SHALL être ignoré.

#### Scenario: Identité
- **WHEN** les logits valent `2.5`
- **THEN** la prédiction et la valeur exposée par le module valent `2.5`

### Requirement: La perte compare sortie et cible de même forme
La perte SHALL être l'erreur quadratique moyenne (`mse`) par défaut, ou l'erreur absolue moyenne (`mae`) si demandée. Logits et cible SHALL avoir la même forme. Une cible non finie ou une forme différente SHALL lever `ValueError` avant le critère.

#### Scenario: MSE nulle
- **WHEN** logits et cible valent tous `1.0`
- **THEN** la perte `mse` vaut `0`

#### Scenario: MAE d'un écart unitaire
- **WHEN** la tâche utilise `mae`, le logit vaut `2` et la cible vaut `1`
- **THEN** la perte vaut `1`

#### Scenario: Forme différente
- **WHEN** les logits ont la forme `(2, 1)` et la cible `(2, 2)`
- **THEN** l'erreur nomme les deux formes

#### Scenario: Cible non finie
- **WHEN** une cible vaut `NaN`
- **THEN** une `ValueError` est levée

#### Scenario: Perte inconnue
- **WHEN** la perte demandée est `bce`
- **THEN** l'erreur cite `mse` et `mae`

### Requirement: Les métriques sont mae, rmse et r2
`compute` SHALL rendre exactement `mae`, `rmse` et `r2`. Une époque vide SHALL rendre `0` pour chaque clef. Si la variance de la cible est nulle, `r2` SHALL valoir `0`.

#### Scenario: Prédiction parfaite
- **WHEN** prédictions et cibles sont identiques et non constantes
- **THEN** `mae` vaut `0`, `rmse` vaut `0`, `r2` vaut `1`

#### Scenario: Cible constante
- **WHEN** toutes les cibles valent `3` et les prédictions aussi
- **THEN** `r2` vaut `0`

#### Scenario: Époque vide
- **WHEN** `compute` est appelé sans `update`
- **THEN** `mae`, `rmse` et `r2` valent `0`

### Requirement: Pas de matrice de confusion en régression
Les métriques de régression SHALL ne pas exposer `confusion_matrix`. Le module d'entraînement SHALL ne pas journaliser d'image de confusion pour cette tâche.

#### Scenario: Fin d'époque de validation
- **WHEN** une époque de validation se termine avec la tâche régression
- **THEN** aucune figure de matrice de confusion n'est exigée pour cette tâche

### Requirement: Le CSV n'a que la prédiction
Le fichier de prédiction d'une tâche régression SHALL contenir `id` et `prediction` pour une sortie, ou `id` et `prediction_k` pour plusieurs sorties. Il SHALL ne contenir aucune colonne `probability`.

#### Scenario: Une sortie
- **WHEN** une prédiction régression à une sortie écrit le CSV
- **THEN** les colonnes sont `id` et `prediction`
