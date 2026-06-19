"""tests/test_unet.py"""
import pytest
import torch

from models.deep_learning.unet import UNet, build_unet, DoubleConv, Down, Up


@pytest.fixture
def cfg():
    return {
        "unet": {
            "in_channels": 14,
            "num_classes": 7,
            "encoder_channels": [32, 64, 128, 256],
            "dropout": 0.0,
            "batch_size": 2,
            "epochs": 1,
            "learning_rate": 1e-4,
            "scheduler": "cosine",
            "patience": 5,
            "mixed_precision": False,
        }
    }


def test_double_conv_output_shape():
    layer = DoubleConv(3, 64)
    x = torch.randn(2, 3, 64, 64)
    out = layer(x)
    assert out.shape == (2, 64, 64, 64)


def test_down_halves_spatial():
    down = Down(64, 128)
    x = torch.randn(2, 64, 64, 64)
    out = down(x)
    assert out.shape == (2, 128, 32, 32)


def test_unet_forward_shape(cfg):
    model = build_unet(cfg)
    x = torch.randn(2, 14, 256, 256)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 7, 256, 256), f"Unexpected shape: {out.shape}"


def test_unet_forward_small_patch(cfg):
    model = build_unet(cfg)
    x = torch.randn(1, 14, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 7, 64, 64)


def test_unet_param_count(cfg):
    model = build_unet(cfg)
    assert model.param_count > 0


def test_unet_odd_spatial(cfg):
    """U-Net should handle odd spatial dims via padding in Up blocks."""
    model = build_unet(cfg)
    x = torch.randn(1, 14, 65, 65)
    with torch.no_grad():
        out = model(x)
    assert out.shape[2:] == (65, 65)
