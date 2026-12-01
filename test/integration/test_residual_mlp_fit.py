"""Un MLP résiduel s'entraîne une époque sur le sample binaire."""

import pytorch_lightning as pl

from ia_xp_plateform.factory import create_datamodule, create_model
from ia_xp_plateform.module import ClassificationModule


def test_residual_mlp_trains_as_a_binary_classifier(tmp_path, sample_dataframe):
    data_path = tmp_path / "data.csv"
    sample_dataframe.to_csv(data_path, index=False)
    datamodule = create_datamodule(
        "table",
        data_path=data_path,
        target_columns="target",
        batch_size=4,
    )
    module = ClassificationModule(
        model=create_model(
            "residual_mlp",
            input_features=2,
            output_features=1,
            hidden_features=4,
            hidden_layers=2,
        ),
        learning_rate=0.05,
    )
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=datamodule)

    assert "val_loss" in trainer.callback_metrics
