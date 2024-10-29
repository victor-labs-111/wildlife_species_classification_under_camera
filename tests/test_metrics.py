import numpy as np
import pandas as pd
import pytest

from camshift.metrics import camera_bootstrap, macro_f1, per_class


def test_macro_f1_by_hand():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    # class 0: tp1 fp1 fn1 -> 0.5 ; class 1: tp2 fp1 fn0 -> 0.8 ; class 2: 0
    assert macro_f1(y, p) == pytest.approx((0.5 + 0.8 + 0.0) / 3)


def test_macro_f1_ignores_classes_only_in_predictions():
    # class 5 is never true here; WILDS averages over true classes only
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 5, 1, 1])
    f0 = 2 * 1 * 0.5 / 1.5
    assert macro_f1(y, p) == pytest.approx((f0 + 1.0) / 2)


def test_per_class_support_and_f1():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    t = per_class(y, p, {0: "a", 1: "b", 2: "c"}).set_index("label")
    assert t.support.tolist() == [2, 2, 1]
    assert t.predicted.tolist() == [2, 3, 0]
    assert t.f1.mean() == pytest.approx(macro_f1(y, p))


def test_camera_bootstrap_constant_stat():
    df = pd.DataFrame({"camera": [1, 1, 2, 3], "x": [1.0, 1.0, 1.0, 1.0]})
    r = camera_bootstrap(df, lambda g: g.x.mean(), n_boot=50)
    assert r["lo"] == r["hi"] == r["estimate"] == 1.0
    assert r["n_cameras"] == 3


def test_camera_bootstrap_skips_undefined():
    df = pd.DataFrame({"camera": [1, 2], "x": [np.nan, 1.0]})
    r = camera_bootstrap(df, lambda g: g.x.dropna().mean() if g.x.notna().any() else np.nan, n_boot=200)
    assert 0 < r["n_boot_used"] < 200
