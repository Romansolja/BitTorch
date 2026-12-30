import numpy as np
from sklearn.linear_model import Ridge

import main
from app.features import FEATURE_CANDIDATES, make_features


def _features(df):
    feat = make_features(df.reset_index())
    return feat.dropna(subset=FEATURE_CANDIDATES + ["target_ret_next"]).reset_index(drop=True)


def test_window_is_labelled_with_the_next_day():
    days = np.arange(40)
    X, y = main.create_sequences(days.reshape(-1, 1), days + 1, 30)

    assert len(X) == 11
    assert (y == X[:, -1, 0] + 1).all()


def test_fold_splits_line_up(make_ohlcv):
    feat = _features(make_ohlcv(700))
    fold = main.Fold(train_end=400, val_end=490, test_end=580)
    data = main.prepare_fold_data(feat, FEATURE_CANDIDATES, fold, 30)
    target = feat["target_ret_next"].values.astype(np.float32)

    np.testing.assert_array_equal(data.ytr, target[29:400])
    np.testing.assert_array_equal(data.yva, target[400:490])
    np.testing.assert_array_equal(data.yte, target[490:580])

    # Last row of each test window is the day before its target
    last_rows = data.scaler.transform(feat[FEATURE_CANDIDATES].values[490:580].astype(np.float32))
    np.testing.assert_allclose(data.Xte[:, -1], last_rows, rtol=1e-5)
    np.testing.assert_allclose(data.lastret_test, feat["ret_1"].values[490:580], rtol=1e-5)


def test_finds_a_planted_one_day_signal(make_ohlcv):
    # MA(1) returns: predictable one day out, pure noise two days out
    feat = _features(make_ohlcv(1500, ma=0.9))
    fold = main.Fold(train_end=900, val_end=990, test_end=len(feat))
    data = main.prepare_fold_data(feat, FEATURE_CANDIDATES, fold, 30)
    ridge = Ridge(alpha=1.0).fit(data.Xtr[:, -1], data.ytr)

    assert main.directional_accuracy(data.yte, ridge.predict(data.Xte[:, -1])) > 0.6
