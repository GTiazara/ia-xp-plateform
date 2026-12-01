# Spec Delta

## Purpose

Fournir un perceptron multicouche à connexions résiduelles sur données tabulaires, pour approfondir un réseau sans changer le contrat `BaseModel` ni les tâches.

## ADDED Requirements

### Requirement: La sortie est un logit par sortie
`ResidualMLP` SHALL renvoyer un tenseur de forme `(batch, output_features)` sans sigmoïde ni softmax.

#### Scenario: Forme par défaut
- **WHEN** un `ResidualMLP` par défaut reçoit un batch de 5 exemples à 2 entrées
- **THEN** la sortie a la forme `(5, 1)`

#### Scenario: Plusieurs sorties
- **WHEN** `output_features` vaut 3
- **THEN** la sortie a la forme `(batch, 3)`

### Requirement: Les blocs résiduels gardent la largeur cachée
Après une projection vers `hidden_features`, le réseau SHALL empiler `hidden_layers` blocs qui ajoutent le résultat d'un sous-réseau à leur entrée (skip). `hidden_layers` SHALL être au moins 1.

#### Scenario: Deux blocs
- **WHEN** `hidden_layers` vaut 2
- **THEN** le modèle expose deux blocs résiduels

#### Scenario: Profondeur nulle refusée
- **WHEN** `hidden_layers` vaut 0
- **THEN** une `ValueError` nomme `hidden_layers`

### Requirement: Un skip à poids nuls laisse passer l'entrée du bloc
Quand les poids et biais des deux linéaires d'un bloc sont nuls, la sortie du bloc SHALL être la ReLU de son entrée.

#### Scenario: Bloc à poids nuls
- **WHEN** un bloc résiduel de largeur 4 reçoit un tenseur déjà positif, avec poids et biais à zéro
- **THEN** sa sortie égale son entrée

### Requirement: La factory connaît residual_mlp
`create_model("residual_mlp", ...)` SHALL construire un `ResidualMLP`. Un nom inconnu SHALL citer `residual_mlp` parmi les modèles disponibles.

#### Scenario: Construction par nom
- **WHEN** on appelle `create_model` avec `"residual_mlp"` et des dimensions valides
- **THEN** l'objet obtenu est un `ResidualMLP` prêt à `forward`
