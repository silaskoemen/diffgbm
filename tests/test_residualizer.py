import numpy as np
import pytest

import diffgbm._residualizer as residualizer_module
from diffgbm._residualizer import ConditionalResidualizer
from diffgbm._residualizer import _winsorized_std


def _make_heteroscedastic_data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    mean = X[:, :1] - 0.5 * X[:, 1:2]
    scale = 0.2 + 0.6 / (1.0 + np.exp(-X[:, :1]))
    y = mean + scale * rng.normal(size=(n, 1))
    y = (y - y.mean(axis=0)) / y.std(axis=0)
    return X, y


def _fast_params():
    return {
        "n_estimators": 20,
        "learning_rate": 0.1,
        "max_depth": 3,
        "num_leaves": 7,
        "min_child_samples": 5,
    }


@pytest.mark.parametrize("mode", ["mean", "mean_scale"])
def test_conditional_residualizer_transform_inverse_identity(mode):
    X, y = _make_heteroscedastic_data()
    residualizer = ConditionalResidualizer(
        residualize=mode,
        k_folds=3,
        seed=0,
        extra_params=_fast_params(),
    )
    residualizer.fit(X, y)

    residual = residualizer.transform(X, y)
    reconstructed = residualizer.inverse_transform(X, residual)

    assert residual.shape == y.shape
    assert np.allclose(reconstructed, y)


@pytest.mark.parametrize("mode", ["mean", "mean_scale"])
def test_inverse_transform_tiled_matches_tiled_inverse_transform(mode):
    """The deduplicated tiled inverse transform must match tiling X then inverting."""
    X, y = _make_heteroscedastic_data()
    residualizer = ConditionalResidualizer(
        residualize=mode,
        k_folds=3,
        seed=0,
        extra_params=_fast_params(),
    )
    residualizer.fit(X, y)

    n_tiles = 5
    residual_tiled = np.tile(residualizer.transform(X, y), [n_tiles, 1])

    tiled = residualizer.inverse_transform_tiled(X, residual_tiled, n_tiles)
    reference = residualizer.inverse_transform(np.tile(X, [n_tiles, 1]), residual_tiled)

    assert tiled.shape == residual_tiled.shape
    assert np.allclose(tiled, reference)


@pytest.mark.parametrize("mode", ["mean", "mean_scale"])
def test_conditional_residualizer_oof_residuals_are_standardized(mode):
    X, y = _make_heteroscedastic_data()
    residualizer = ConditionalResidualizer(
        residualize=mode,
        k_folds=3,
        seed=0,
        extra_params=_fast_params(),
    )
    residual = residualizer.fit_transform(X, y)

    assert abs(float(np.mean(residual))) < 0.05
    assert 0.9 < float(_winsorized_std(residual)[0]) < 1.1
    assert 0.8 < float(np.std(residual)) < 1.2


def test_conditional_residualizer_is_deterministic_with_fixed_seed():
    X, y = _make_heteroscedastic_data()
    residualizer_a = ConditionalResidualizer("mean_scale", k_folds=3, seed=123, extra_params=_fast_params())
    residualizer_b = ConditionalResidualizer("mean_scale", k_folds=3, seed=123, extra_params=_fast_params())

    residual_a = residualizer_a.fit_transform(X, y)
    residual_b = residualizer_b.fit_transform(X, y)

    assert np.allclose(residual_a, residual_b)
    assert np.allclose(residualizer_a.mean_oof, residualizer_b.mean_oof)
    assert np.allclose(residualizer_a.scale_oof, residualizer_b.scale_oof)
    assert np.allclose(residualizer_a.residual_global_scale, residualizer_b.residual_global_scale)


def test_conditional_residualizer_train_and_inference_residual_gap_is_bounded():
    X, y = _make_heteroscedastic_data(n=320)
    residualizer = ConditionalResidualizer(
        "mean_scale",
        k_folds=4,
        seed=123,
        extra_params=_fast_params(),
    )

    training_residual = residualizer.fit_transform(X, y)
    inference_residual = residualizer.transform(X, y)
    gap = training_residual - inference_residual

    assert np.std(gap) < 0.5 * np.std(training_residual)
    assert abs(float(np.mean(inference_residual))) < 0.25
    assert 0.65 < float(np.std(inference_residual)) < 1.3


def test_conditional_residualizer_warns_when_k_folds_are_reduced():
    X, y = _make_heteroscedastic_data(n=120)
    residualizer = ConditionalResidualizer(
        "mean",
        k_folds=5,
        seed=0,
        extra_params=_fast_params(),
    )

    with pytest.warns(UserWarning, match="Reducing residualize_k_folds"):
        residualizer.fit(X, y)
    assert residualizer.effective_k_folds == 3


def test_conditional_residualizer_passes_cat_idx_to_lightgbm(monkeypatch):
    calls = []

    class FakeModel:
        def predict(self, X):
            return np.zeros(X.shape[0])

    def fake_fit_one_lgbm_model(**kwargs):
        calls.append(kwargs["cat_idx"])
        return FakeModel()

    monkeypatch.setattr(residualizer_module, "_fit_one_lgbm_model", fake_fit_one_lgbm_model)
    X, y = _make_heteroscedastic_data(n=120)
    residualizer = ConditionalResidualizer(
        "mean_scale",
        k_folds=3,
        seed=0,
        extra_params=_fast_params(),
    )

    residualizer.fit(X, y, cat_idx=[1])

    assert calls
    assert all(call == [1] for call in calls)


def test_conditional_residualizer_scale_floor_handles_degenerate_residuals():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 2))
    y = np.ones((120, 1))
    residualizer = ConditionalResidualizer(
        residualize="mean_scale",
        k_folds=3,
        seed=0,
        extra_params=_fast_params(),
    )

    residual = residualizer.fit_transform(X, y)
    scale = residualizer.predict_scale(X)

    assert np.all(np.isfinite(residual))
    assert np.all(np.isfinite(scale))
    assert np.all(scale > 0)


def test_conditional_residualizer_requires_enough_rows():
    X, y = _make_heteroscedastic_data(n=79)
    residualizer = ConditionalResidualizer(
        residualize="mean",
        k_folds=5,
        seed=0,
        extra_params=_fast_params(),
    )

    with pytest.raises(ValueError, match="at least 80"):
        residualizer.fit(X, y)


def test_residualizer_default_capacity_and_partial_override():
    expected = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": -1,
        "num_leaves": 63,
        "min_child_samples": 10,
    }
    default = ConditionalResidualizer("mean")._model_params()
    assert {key: default[key] for key in expected} == expected
    assert default["early_stopping_rounds"] is None

    overridden = ConditionalResidualizer("mean", extra_params={"num_leaves": 7})._model_params()
    assert {key: overridden[key] for key in expected} == {**expected, "num_leaves": 7}


def test_residualizer_early_stopping_size_gate_falls_back_with_warning():
    """When the dataset is too small for a 50-row inner val, the residualizer should
    warn and fall back to the high-capacity defaults rather than running early stopping
    on too few rows."""
    rng = np.random.default_rng(0)
    n = 120  # fold train ≈ 90, inner val ≈ 13 -> below threshold 50
    X = rng.normal(size=(n, 3))
    y = (X[:, :1] + 0.5 * rng.normal(size=(n, 1))).astype(np.float64)
    y = (y - y.mean(axis=0)) / y.std(axis=0)

    residualizer = ConditionalResidualizer(
        residualize="mean",
        k_folds=3,
        seed=0,
        extra_params={
            "n_estimators": 100,
            "early_stopping_rounds": 30,
            "learning_rate": 0.1,
            "max_depth": 3,
        },
    )
    with pytest.warns(UserWarning, match="Falling back"):
        residualizer.fit(X, y)
    assert residualizer._use_inner_es is False
    # Fallback params should have replaced the user-provided ones.
    resolved = residualizer._resolved_params
    assert resolved["n_estimators"] == 300
    assert resolved["max_depth"] == -1
    assert resolved["num_leaves"] == 63
    assert resolved["min_child_samples"] == 10
    assert "early_stopping_rounds" not in resolved


def test_residualizer_early_stopping_passes_size_gate_with_enough_data():
    """With ample training data the gate should pass and the resolved params should
    keep the user-supplied early-stopping config without falling back."""
    rng = np.random.default_rng(0)
    n = 800  # fold train ≈ 600, inner val ≈ 90 -> above threshold 50
    X = rng.normal(size=(n, 3))
    y = (X[:, :1] + 0.5 * rng.normal(size=(n, 1))).astype(np.float64)
    y = (y - y.mean(axis=0)) / y.std(axis=0)

    residualizer = ConditionalResidualizer(
        residualize="mean",
        k_folds=4,
        seed=0,
        extra_params={
            "n_estimators": 1000,
            "early_stopping_rounds": 30,
            "learning_rate": 0.05,
            "max_depth": 6,
        },
    )
    residualizer.fit(X, y)
    assert residualizer._use_inner_es is True
    assert residualizer._resolved_params["early_stopping_rounds"] == 30
    # Early stopping should pick fewer trees than the 1000-tree budget on this easy target.
    best_iters = [model.best_iteration_ for model in residualizer.mean_models[0]]
    assert all(iter_ < 1000 for iter_ in best_iters)


def test_residualizer_no_early_stopping_when_not_requested():
    """If `early_stopping_rounds` is not in extras, behavior is unchanged: no inner
    split, no fallback, no warning."""
    rng = np.random.default_rng(0)
    n = 800
    X = rng.normal(size=(n, 3))
    y = (X[:, :1] + 0.5 * rng.normal(size=(n, 1))).astype(np.float64)
    y = (y - y.mean(axis=0)) / y.std(axis=0)

    residualizer = ConditionalResidualizer(
        residualize="mean",
        k_folds=4,
        seed=0,
        extra_params=_fast_params(),
    )
    residualizer.fit(X, y)
    assert residualizer._use_inner_es is False


def test_conditional_residualizer_preserves_multioutput_shape():
    X, y1 = _make_heteroscedastic_data()
    y = np.concatenate([y1, -0.5 * y1 + 0.1 * X[:, :1]], axis=1)
    residualizer = ConditionalResidualizer(
        residualize="mean_scale",
        k_folds=3,
        seed=0,
        extra_params=_fast_params(),
    )

    residual = residualizer.fit_transform(X, y)
    reconstructed = residualizer.inverse_transform(X, residualizer.transform(X, y))

    assert residual.shape == y.shape
    assert reconstructed.shape == y.shape
    assert np.allclose(reconstructed, y)
