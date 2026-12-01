# Tasks

## 1. Tâche et métriques

- [x] 1.1 Créer `ia_xp_plateform/task/multilabel.py`. `probabilities` = sigmoïde. `predict` applique le seuil par label, forme `(N, K)`. `loss` exige `(N, K)` avec `K >= 2`, cible de même forme dans `[0, 1]`, puis `BCEWithLogitsLoss`. Perte autre que `bce` → `ValueError` citant `bce`. Vérifier dans `test/unitaire/test_multilabel_task.py` : logits `0,0` → probs `0.5` ; perte `log(2)` si cibles `0,0` ; seuil 0.5 sur `0.2,0.8` → `0,1` ; `K=1` refuse en nommant `1` ; forme différente nomme les formes ; `1.5` refuse `[0, 1]` ; `0.3` est accepté ; logit `80` / cible `0` → perte finie positive. Lancer `poetry run pytest -q test/unitaire/test_multilabel_task.py`.

- [x] 1.2 Créer `MultilabelClassificationMetrics`. `update(probabilities, targets, threshold)`. `compute` rend `acc`, `precision`, `recall`, `f1`, `ap`, `mcc` (Hamming + macro + moyennes). `confusion_matrix` = micro 2×2. `reset` vide. Vérifier dans `test/unitaire/test_multilabel_metrics.py` le scénario prédictions `[[1,0],[1,1]]` / cibles `[[1,0],[0,1]]` (`acc=0.75`), époque vide à 0, et une matrice micro cohérente. Lancer `poetry run pytest -q test/unitaire/test_multilabel_metrics.py`.

- [x] 1.3 Enregistrer `multilabel` dans `TASKS`. `create_task` défaut de classe. Nom inconnu cite `binary`, `multiclass`, `multilabel`. Adapter `test/unitaire/test_task_factory.py`. Lancer `poetry run pytest -q test/unitaire/test_task_factory.py test/unitaire/test_multilabel_task.py`.

## 2. Module, config, doc

- [x] 2.1 Brancher `MultilabelTask` dans `ClassificationModule`, `Predictor`, `build_task` (`new_metrics` / `observe` avec seuil). Test module : `forward` = sigmoïde des logits à 2 sorties ; cible hors `[0, 1]` refusée. Lancer `poetry run pytest -q test/unitaire/test_classification_module.py test/unitaire/test_predictor.py`.

- [x] 2.2 Ajouter `conf/task/multilabel.yaml` (`name: multilabel`, `loss: bce`). Ne pas modifier `conf/config.yaml`, `train_perceptron.yaml`, `train_mlp.yaml`. Test config : défaut reste `binary` ; `task=multilabel` → `multilabel` / `bce`. Lancer `poetry run pytest -q test/unitaire/test_configuration.py`.

- [x] 2.3 README : décrire multilabel (sigmoïde par label, BCE, seuil, F1 macro, CSV `probability_k`/`prediction_k`). Dire que binary/multiclass ne changent pas. Ajouter `multilabel.yaml` à l'arbre et la ligne factory. Aucun nombre de `conf/` dans les phrases. Vérifier que le README contient `multilabel` et `macro`.

- [x] 2.4 Test d'intégration : MLP à 2 sorties, 2 colonnes cibles 0/1, `task=multilabel`, 1 époque. `val_acc`/`val_f1`/`val_ap` dans `[0,1]`, `val_mcc` dans `[-1,1]`. Predict écrit `prediction_0`, `prediction_1`, `probability_0`, `probability_1`. Fichier unique `test/integration/test_multilabel_fit.py`. Lancer `poetry run pytest -q test/integration/test_multilabel_fit.py test/integration/test_classification_fit.py`.

## 3. Suite

- [x] 3.1 Lancer `poetry run pytest -q`. Suite verte, pas de nouvelle dépendance, pas de `checkpoints/` ni `predictions.csv` laissés par les tests.
