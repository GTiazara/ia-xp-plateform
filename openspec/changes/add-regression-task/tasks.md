# Tasks

## 1. Tâche et métriques

- [x] 1.1 Créer `ia_xp_plateform/task/regression.py`. `probabilities` et `predict` renvoient les logits (seuil ignoré). `loss` : `mse` (défaut) ou `mae` ; même forme ; cible finie ; sinon `ValueError`. Perte inconnue cite `mae` et `mse`. Tests dans `test/unitaire/test_regression_task.py` : identité `2.5` ; MSE nulle ; MAE d'écart 1 ; formes différentes ; NaN refusé ; `bce` cite les pertes. Lancer `poetry run pytest -q test/unitaire/test_regression_task.py`.

- [x] 1.2 Créer `RegressionMetrics` (`mae`, `rmse`, `r2`), sans `confusion_matrix`. Époque vide → 0. Prédiction parfaite → mae/rmse 0, r2 1. Cible constante → r2 0. Tests dans `test/unitaire/test_regression_metrics.py`. Lancer `poetry run pytest -q test/unitaire/test_regression_metrics.py`.

- [x] 1.3 Enregistrer `regression` dans `TASKS`. Adapter `test_task_factory.py` (noms connus + défaut `mse`). Lancer `poetry run pytest -q test/unitaire/test_task_factory.py test/unitaire/test_regression_task.py`.

## 2. Module, prédiction, config, doc

- [x] 2.1 Brancher la tâche dans module / predictor / `build_task`. `_log_confusion_matrix` ne fait rien sans `confusion_matrix`. Tests module : forward = identité ; pas d'attribut confusion sur les métriques. Lancer `poetry run pytest -q test/unitaire/test_classification_module.py`.

- [x] 2.2 `prediction_frame(..., regression=False)` : en régression, `id`+`prediction` ou `prediction_k`, sans `probability`. `run_predict` active ce mode pour `RegressionTask`. Tests dans `test_predictor.py` ou voisin. Lancer `poetry run pytest -q test/unitaire/test_predictor.py`.

- [x] 2.3 Ajouter `conf/task/regression.yaml` (`loss: mse`). Ne pas modifier les YAML d'expérience. Test config `task=regression` → `regression`/`mse`. Lancer `poetry run pytest -q test/unitaire/test_configuration.py`.

- [x] 2.4 README : régression = pas d'activation, MSE/MAE, mae/rmse/r2, CSV sans probabilité ; le module saute la confusion ; classification inchangée. Arbre conf + ligne factory. Vérifier `régression` et `rmse` dans le README.

- [x] 2.5 Intégration `test/integration/test_regression_fit.py` : MLP 1 sortie, cible continue, 1 époque ; `val_mae`/`val_rmse` ≥ 0 ; `val_r2` fini ; predict → `id`,`prediction`. Lancer avec `test_classification_fit.py`.

## 3. Suite

- [x] 3.1 `poetry run pytest -q` : suite verte, pas de nouvelle dépendance, pas de fichiers tests à la racine.
