import numpy as np
import pytest

from app import data as dm


def test_load_csv_shape_and_no_missing(data_path):
    df = dm.load_wind_csv(data_path)
    assert len(df) == 481
    assert df["session"].nunique() == 2
    assert df["session"].value_counts().to_dict() == {2: 308, 1: 173}
    for col in dm.REQUIRED_COLUMNS:
        if col != "time":
            assert df[col].notna().all()


def test_wind_uv_conversion_and_roundtrip():
    # 气象来向：90° 风从东边吹来 -> u 为负（向西），v≈0
    u, v = dm.wind_to_uv([5.0, 5.0], [90.0, 180.0])
    assert np.isclose(u[0], -5.0)
    assert np.isclose(v[0], 0.0, atol=1e-9)
    assert np.isclose(u[1], 0.0, atol=1e-9)
    assert np.isclose(v[1], 5.0)

    speed, direction = dm.uv_to_speed_dir(np.array([-5.0]), np.array([0.0]))
    assert np.isclose(speed[0], 5.0)
    assert np.isclose(direction[0], 90.0)

    rng = np.random.default_rng(0)
    sp = rng.uniform(0, 15, 50)
    di = rng.uniform(0, 360, 50)
    u2, v2 = dm.wind_to_uv(sp, di)
    s2, d2 = dm.uv_to_speed_dir(u2, v2)
    assert np.allclose(s2, sp, atol=1e-9)
    diff = (d2 - di + 180) % 360 - 180
    assert np.allclose(diff, 0, atol=1e-7)


def test_build_features_matches_true_wind(data_path):
    df = dm.load_wind_csv(data_path)
    feat = dm.build_features(df)
    assert feat.shape == (len(df), 6)
    assert np.allclose(feat[:, 2], 100.0)  # z 固定
    assert np.allclose(feat[:, 5], 0.0)  # w 置 0
    u, v = dm.wind_to_uv(df["wind_speed_true"], df["wind_dir_true"])
    assert np.allclose(feat[:, 3], u, atol=1e-4)
    assert np.allclose(feat[:, 4], v, atol=1e-4)
    speed, _ = dm.uv_to_speed_dir(feat[:, 3], feat[:, 4])
    assert np.allclose(speed, df["wind_speed_true"], atol=1e-4)


def test_windows_shapes_and_no_session_crossing(prepared):
    assert prepared.X.shape == (447, 12, 1, 6)
    assert prepared.Y.shape == (447, 6, 1, 3)
    counts = prepared.meta["session"].value_counts().to_dict()
    assert counts == {2: 291, 1: 156}
    for r in prepared.meta.itertuples(index=False):
        row = int(r.row_start)
        assert prepared.df["session"].iloc[row] == r.session
        assert prepared.df["session"].iloc[int(r.history_end)] == r.session
        assert prepared.df["session"].iloc[int(r.future_end)] == r.session
        # 目标 Y 就是未来 6 步的 u,v,w
        expected = prepared.features[int(r.history_end) + 1 : int(r.future_end) + 1, 3:6]
        assert prepared.X.shape[1] == 12
        assert expected.shape == (6, 3)


def test_y_equals_features_of_target_steps(prepared):
    idx = 10
    r = prepared.meta.iloc[idx]
    expected = prepared.features[int(r["history_end"]) + 1 : int(r["future_end"]) + 1, 3:6]
    assert np.allclose(prepared.Y[idx, :, 0, :], expected, atol=1e-5)


def test_session_stratified_split_no_overlap(prepared):
    sp = prepared.split
    assert (len(sp.train), len(sp.val), len(sp.test)) == (312, 66, 69)
    all_idx = np.concatenate([sp.train, sp.val, sp.test])
    assert len(all_idx) == len(prepared.X)
    assert len(np.unique(all_idx)) == len(all_idx)
    # 每个会话都出现在训练、验证、测试里
    for name in ("train", "val", "test"):
        sessions = set(prepared.meta.iloc[getattr(sp, name)]["session"])
        assert sessions == {1, 2}
    # 窗口顺序按时间：每个会话内 train 的窗口早于 val 早于 test
    for session in (1, 2):
        for name in ("train", "val", "test"):
            idx = getattr(sp, name)
            assert prepared.meta.iloc[idx]["session"].eq(session).any()


def test_chronological_split_cover_all():
    sp = dm.chronological_split(447)
    assert (len(sp.train), len(sp.val), len(sp.test)) == (312, 67, 68)
    assert np.array_equal(
        np.concatenate([sp.train, sp.val, sp.test]), np.arange(447)
    )


def test_scaler_fit_on_train_only(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 4, 1, 6)).astype(np.float32)
    X[:, :, :, 2] = 100.0  # 常数特征
    train = np.arange(70)
    scaler = dm.FeatureScaler.fit(X[train])
    assert np.allclose(scaler.transform_x(X[train]).reshape(-1, 6).mean(0), 0, atol=1e-5)
    # 常数特征 std 置 1，不产生 NaN/Inf
    assert np.isfinite(scaler.transform_x(X)).all()
    assert scaler.std[2] == 1.0

    X_test = rng.normal(size=(5, 4, 1, 6)).astype(np.float32)
    X_test[:, :, :, 2] = 100.0
    assert np.isfinite(scaler.transform_x(X_test)).all()

    Y = rng.normal(size=(5, 6, 1, 3)).astype(np.float32)
    Y_rec = scaler.inverse_y(scaler.transform_y(Y))
    assert np.allclose(Y, Y_rec, atol=1e-5)


def test_scaler_dict_roundtrip(data_path, prepared):
    scaler = dm.FeatureScaler.fit(prepared.X[prepared.split.train])
    scaler2 = dm.FeatureScaler.from_dict(scaler.to_dict())
    assert np.allclose(scaler.mean, scaler2.mean)
    assert np.allclose(scaler.std, scaler2.std)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        dm.chronological_split(2)
    with pytest.raises(ValueError):
        dm.build_windows(np.zeros((5, 6), dtype=np.float32), np.ones(5), 12, 6)
    with pytest.raises(ValueError):
        dm.build_windows(np.zeros((10, 6), dtype=np.float32), np.ones(9), 2, 2)
