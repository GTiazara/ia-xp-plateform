# Spec Delta

## Purpose

Entraîner et mesurer une classification où chaque ligne active plusieurs labels indépendants, un par logit, avec un seuil commun et des métriques macro sur ces labels.

## ADDED Requirements

### Requirement: La probabilité est une sigmoïde par logit
Les probabilités SHALL être la sigmoïde de chaque logit. Elles SHALL rester dans `(0, 1)` et SHALL ne pas sommer à 1 entre labels.

#### Scenario: Deux logits
- **WHEN** les logits d'une ligne sont `0` et `0`
- **THEN** chaque probabilité vaut `0.5`

### Requirement: Chaque label est décidé au seuil du module
La classe d'un label SHALL valoir `1` si sa probabilité atteint le seuil du module, sinon `0`. La forme prédite SHALL être `(N, K)`.

#### Scenario: Seuil 0.5
- **WHEN** les probabilités sont `0.2` et `0.8` et le seuil vaut `0.5`
- **THEN** les classes prédites sont `0` et `1`

### Requirement: La perte est l'entropie croisée binaire des logits
La perte SHALL être l'entropie croisée binaire calculée sur les logits et la cible de même forme. Elle SHALL rester finie quand un logit est très grand.

#### Scenario: Logits nuls et cibles nulles
- **WHEN** les logits sont tous `0` et les cibles toutes `0`, avec `K = 2`
- **THEN** la perte vaut `log(2)`

#### Scenario: Logit saturé
- **WHEN** un logit vaut `80` et sa cible vaut `0`
- **THEN** la perte est finie et strictement positive

### Requirement: La cible a la même forme et reste dans [0, 1]
La tâche SHALL exiger des logits `(N, K)` avec `K >= 2` et une cible de même forme. Chaque valeur de cible SHALL être dans `[0, 1]`. Sinon la tâche SHALL lever `ValueError` avant le critère, en citant `[0, 1]` ou le nombre de logits reçu.

#### Scenario: Une seule sortie
- **WHEN** les logits ont la forme `(2, 1)`
- **THEN** l'erreur nomme `1`

#### Scenario: Forme différente
- **WHEN** les logits ont la forme `(2, 3)` et la cible `(2, 1)`
- **THEN** l'erreur nomme les deux formes

#### Scenario: Valeur hors intervalle
- **WHEN** une cible vaut `1.5`
- **THEN** l'erreur contient `[0, 1]`

#### Scenario: Cible souple
- **WHEN** une cible vaut `0.3` et les formes coincident
- **THEN** la perte est calculée sans erreur

### Requirement: Les métriques sont macro sur les labels
`compute` SHALL rendre `acc`, `precision`, `recall`, `f1`, `ap` et `mcc`. `acc` SHALL être la justesse de Hamming. La précision, le rappel et le F1 SHALL être la moyenne des `K` labels, un label sans compte valant 0. `ap` SHALL être la moyenne des average precisions par label. `mcc` SHALL être la moyenne des MCC binaires par label, un dénominateur nul valant 0.

#### Scenario: Deux labels, un lot
- **WHEN** les prédictions sont `[[1, 0], [1, 1]]` et les cibles `[[1, 0], [0, 1]]`
- **THEN** `acc` vaut `0.75`, la précision macro vaut `0.75`, le rappel macro vaut `1`

#### Scenario: Époque vide
- **WHEN** `compute` est appelé sans aucun `update`
- **THEN** chaque clef vaut `0`

### Requirement: La matrice de confusion est micro 2×2
`confusion_matrix` SHALL agréger tous les labels en une matrice 2×2 (lignes = réel, colonnes = prédit).

#### Scenario: Agrégation
- **WHEN** un lot a un vrai positif et un vrai négatif sur des labels distincts
- **THEN** la matrice compte un VP et un VN

### Requirement: Le CSV garde une décision par label
Quand les probabilités et les classes ont `K` colonnes, le fichier de prédiction SHALL contenir `probability_k` et `prediction_k` pour chaque label.

#### Scenario: Deux labels
- **WHEN** une prédiction multilabel écrit le CSV
- **THEN** les colonnes incluent `probability_0`, `prediction_0`, `probability_1`, `prediction_1`
