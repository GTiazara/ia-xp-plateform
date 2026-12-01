# Tasks

## 1. Modèle et factory

- [x] 1.1 Créer `ResidualBlock` et `ResidualMLP` dans `ia_xp_plateform/models/residual_mlp.py` (stem, `hidden_layers` blocs, tête logits). Refuser `hidden_layers < 1`, `hidden_features < 1`, etc. Tests dans `test/unitaire/test_residual_mlp_model.py` : formes, deux blocs, skip à poids nuls, refus profondeur 0. Lancer `poetry run pytest -q test/unitaire/test_residual_mlp_model.py`.

- [x] 1.2 Enregistrer `residual_mlp` dans `MODELS` et `models/__init__.py`. Adapter `test_model_factory.py`. Lancer `poetry run pytest -q test/unitaire/test_model_factory.py`.

## 2. Config, doc, intégration

- [x] 2.1 Ajouter `conf/model/residual_mlp.yaml`. Ne pas modifier les YAML d'expérience. Test config `model=residual_mlp` charge le nom. Lancer `poetry run pytest -q test/unitaire/test_configuration.py`.

- [x] 2.2 README : décrire le MLP résiduel (skip), ligne factory, arbre conf. Aucun nombre de `conf/` dans les phrases. Vérifier `résiduel` ou `residual` dans le README.

- [x] 2.3 Test d'intégration : fit 1 époque d'un `residual_mlp` sur le sample binaire ; `val_loss` présent. Fichier unique sous `test/integration/`. Lancer avec `test_classification_fit.py`.

## 3. Suite

- [x] 3.1 `poetry run pytest -q` : suite verte, pas de nouvelle dépendance, pas de fichiers tests à la racine.
