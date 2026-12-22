import numpy as np
import pytest
import torch

from app import data as dm
from app.model import WindFormer, WindFormerConfig, WindPredictionLoss
from app.inference import history_to_features


def test_model_forward_shape():
    config = WindFormerConfig(d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32)
    model = WindFormer(config)
    x = torch.randn(2, 12, 1, 6)
    y = model(x)
    assert y.shape == (2, 6, 1, 3)
    assert model.count_parameters() > 0
    assert y.isfinite().all()


def test_residual_init_matches_persistence():
    config = WindFormerConfig(
        d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32, residual=True
    )
    model = WindFormer(config).eval()
    x = torch.randn(3, 12, 1, 6)
    with torch.no_grad():
        y = model(x)
    last_uv = x[:, -1, 0, 3:5]
    for k in range(6):
        assert torch.allclose(y[:, k, 0, :2], last_uv, atol=1e-6)
    # w 无残差基值，初始输出为 0
    assert torch.allclose(y[..., 2], torch.zeros_like(y[..., 2]), atol=1e-6)


def test_no_residual_variant():
    config = WindFormerConfig(
        d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32, residual=False
    )
    model = WindFormer(config)
    x = torch.randn(2, 12, 1, 6)
    y = model(x)
    assert y.shape == (2, 6, 1, 3)


def test_loss_keys_and_zero_for_perfect():
    criterion = WindPredictionLoss()
    target = torch.zeros(2, 6, 1, 3)
    out = criterion(target, target)
    assert set(out) == {"loss", "mse", "direction", "magnitude"}
    assert float(out["loss"]) == pytest.approx(0.0, abs=1e-6)
    pred = torch.ones(2, 6, 1, 3)
    out2 = criterion(pred, target)
    assert float(out2["loss"]) > 0
    assert torch.isfinite(out2["loss"])


def test_bad_input_shape_raises():
    model = WindFormer(WindFormerConfig(d_model=16, nhead=2, num_encoder_layers=1, dim_feedforward=32))
    try:
        model(torch.randn(2, 12, 6))
    except ValueError as e:
        assert "输入应为" in str(e)
    else:
        raise AssertionError("应抛出 ValueError")


def test_predictor_loads_and_predicts(predictor):
    assert predictor.input_steps == 12
    assert predictor.future_steps == 6
    assert predictor.meta["params"] > 0
    feats = history_to_features([2.0] * 12, [180.0] * 12)
    assert feats.shape == (12, 6)
    out1 = predictor.predict_features(feats)
    out2 = predictor.predict_features(feats)
    assert out1.shape == (6, 2)
    assert np.isfinite(out1).all()
    assert np.allclose(out1, out2)  # 确定性推理

    out3 = predictor.predict_history([2.0] * 12, [180.0] * 12)
    assert np.allclose(out1, out3, atol=1e-6)


def test_predict_windows_matches_single(predictor, prepared):
    X_test = prepared.X[prepared.split.test]
    batch = predictor.predict_windows(X_test[:3])
    assert batch.shape == (3, 6, 2)
    # 单条推理：先标准化再前向，结果应与批量一致
    for i in range(3):
        single = predictor.predict_features(X_test[i, :, 0, :])
        assert np.allclose(batch[i], single, atol=1e-4)


def test_history_to_features_validation():
    try:
        history_to_features([1.0, 2.0], [0.0])
    except ValueError as e:
        assert "等长" in str(e)
    else:
        raise AssertionError("应抛出 ValueError")
    try:
        history_to_features(np.zeros((2, 2)), np.zeros(2))
    except ValueError:
        pass
    else:
        raise AssertionError("应抛出 ValueError")
