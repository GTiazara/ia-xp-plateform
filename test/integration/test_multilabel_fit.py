"""Un MLP à deux logits s'entraîne comme une tâche multilabel."""

from types import SimpleNamespace

import pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger

from ia_xp_plateform.callback import CallbackConfig, create_callbacks
from ia_xp_plateform.cli.command.predict import run_predict
from ia_xp_plateform.factory import create_datamodule, create_model, create_task
from ia_xp_plateform.module import ClassificationModule


def _two_label_frame() -> pd.DataFrame:
    """Trente lignes, deux colonnes cibles 0/1."""
    return pd.DataFrame(
        {
            "id": list(range(30)),
            "a": [float(index) for index in range(30)],
            "b": [float(index % 5) for index in range(30)],
            "y0": [float(index % 2) for index in range(30)],
            "y1": [float((index // 2) % 2) for index in range(30)],
        }
    )


def test_multilabel_fit_logs_macro_scores_and_writes_one_decision_per_label(
    tmp_path,
):
    data_path = tmp_path / "data.csv"
    _two_label_frame().to_csv(data_path, index=False)
    datamodule = create_datamodule(
        "table",
        data_path=data_path,
        target_columns=["y0", "y1"],
        batch_size=8,
    )
    module = ClassificationModule(
        model=create_model("mlp", input_features=2, output_features=2),
        learning_rate=0.05,
        task=create_task("multilabel"),
    )
    trainer = pl.Trainer(
        max_epochs=1,
        callbacks=create_callbacks(
            CallbackConfig(output_dir=tmp_path, early_stopping_patience=2)
        ),
        accelerator="cpu",
        devices=1,
        logger=CSVLogger(save_dir=tmp_path, name="logs"),
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=datamodule)
    metrics = trainer.callback_metrics

    assert 0.0 <= metrics["val_acc"] <= 1.0
    assert 0.0 <= metrics["val_f1"] <= 1.0
    assert 0.0 <= metrics["val_ap"] <= 1.0
    assert -1.0 <= metrics["val_mcc"] <= 1.0

    predictions = tmp_path / "predictions.csv"
    run_predict(
        SimpleNamespace(
            data=str(data_path),
            hdf_key=None,
            features=["a", "b"],
            target=["y0", "y1"],
            id_column="id",
            input_features=2,
            output_features=2,
            hidden_features=None,
            hidden_layers=None,
            model="mlp",
            threshold=0.5,
            checkpoint=trainer.checkpoint_callback.best_model_path,
            output=str(predictions),
            task="multilabel",
            loss="bce",
        )
    )
    written = pd.read_csv(predictions)

    assert list(written.columns) == [
        "id",
        "probability_0",
        "prediction_0",
        "probability_1",
        "prediction_1",
    ]
