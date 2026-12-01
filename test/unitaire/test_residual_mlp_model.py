"""Tests unitaires de `ResidualMLP`."""

import pytest
import torch
from torch import nn

from ia_xp_plateform.models.base import BaseModel
from ia_xp_plateform.models.residual_mlp import ResidualBlock, ResidualMLP


def test_default_output_is_one_logit_per_example():
    model = ResidualMLP()
    output = model(torch.randn(5, 2))

    assert isinstance(model, BaseModel)
    assert output.shape == (5, 1)


def test_output_features_sets_the_number_of_logits():
    model = ResidualMLP(input_features=4, output_features=3, hidden_features=8)
    output = model(torch.randn(2, 4))

    assert output.shape == (2, 3)


def test_two_hidden_layers_mean_two_residual_blocks():
    model = ResidualMLP(
        input_features=2,
        output_features=1,
        hidden_features=4,
        hidden_layers=2,
    )

    assert model.hidden_layers == 2
    assert len(model.blocks) == 2
    assert all(isinstance(block, ResidualBlock) for block in model.blocks)
    assert model(torch.randn(3, 2)).shape == (3, 1)


def test_a_zero_weight_block_passes_a_positive_input():
    block = ResidualBlock(width=4)
    with torch.no_grad():
        block.linear1.weight.zero_()
        block.linear1.bias.zero_()
        block.linear2.weight.zero_()
        block.linear2.bias.zero_()
    x = torch.ones(2, 4)

    assert torch.equal(block(x), x)


def test_hidden_layers_must_be_at_least_one():
    with pytest.raises(ValueError, match="hidden_layers"):
        ResidualMLP(hidden_layers=0)


def test_the_head_can_leave_the_unit_interval():
    model = ResidualMLP(input_features=2, output_features=1, hidden_features=4)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.fill_(2.0)

    output = model(torch.zeros(1, 2))

    assert isinstance(model.head, nn.Linear)
    assert output.item() > 1.0
