import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_pinball_loss
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import QuantileLoss
from bokbokbok.eval_metrics.regression import QuantileMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _reference_loss(prediction, y, alpha):
    return np.array([alpha * (target - pred) if target >= pred
                     else (1 - alpha) * (pred - target)
                     for pred, target in zip(prediction, y)])


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.5, 0.9, 0.99])
def test_quantile_subgradient_matches_finite_differences(alpha):
    y = np.array([-3.0, 0.0, 1.0, 5.0])
    prediction = np.array([-4.0, 0.5, -1.0, 8.0])
    objective = QuantileLoss(alpha)
    grad, hess = objective(prediction, _Labels(y))
    step = 1e-5
    plus = _reference_loss(prediction + step, y, alpha)
    minus = _reference_loss(prediction - step, y, alpha)
    np.testing.assert_allclose(grad, (plus - minus) / (2 * step), rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(grad, [-alpha, 1 - alpha, -alpha, 1 - alpha])
    np.testing.assert_array_equal(hess, np.ones_like(y))
    # Pinball's actual second derivative is zero here, not the unit surrogate.
    numerical_hess = (objective(prediction + step, _Labels(y))[0] -
                      objective(prediction - step, _Labels(y))[0]) / (2 * step)
    np.testing.assert_array_equal(numerical_hess, np.zeros_like(y))


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_quantile_zero_residual_subgradient_and_perfect_metric(alpha):
    y = np.array([-2.0, 0.0, 3.0])
    grad, hess = QuantileLoss(alpha)(y, _Labels(y))
    np.testing.assert_array_equal(grad, np.zeros(3))
    np.testing.assert_array_equal(hess, np.ones(3))
    assert -alpha <= grad[0] <= 1 - alpha
    assert QuantileMetric(alpha)(y, _Labels(y)) == (f"Quantile_alpha{alpha}", 0.0, False)


@pytest.mark.parametrize("alpha", [0.01, 0.1, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("xgboost", [False, True])
def test_quantile_metric_matches_sklearn_and_definition(alpha, xgboost):
    y = np.array([-3.0, 0.0, 1.0, 5.0, 10.0])
    prediction = np.array([-4.0, 0.0, -1.0, 8.0, 7.0])
    result = QuantileMetric(alpha, XGBoost=xgboost)(prediction, _Labels(y))
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == f"Quantile_alpha{alpha}"
    assert result[1] == pytest.approx(mean_pinball_loss(y, prediction, alpha=alpha))
    assert result[1] == pytest.approx(_reference_loss(prediction, y, alpha).mean())
    if not xgboost:
        assert result[2] is False


def test_quantile_default_is_half_mae_not_mean_squared_error():
    y = np.array([-1.0, 0.0, 2.0])
    prediction = np.array([1.0, 0.0, -3.0])
    grad, hess = QuantileLoss()(prediction, _Labels(y))
    np.testing.assert_array_equal(grad, [0.5, 0.0, -0.5])
    np.testing.assert_array_equal(hess, np.ones(3))
    assert QuantileMetric()(prediction, _Labels(y))[1] == pytest.approx(mean_absolute_error(y, prediction) / 2)


@pytest.mark.parametrize("factory", [QuantileLoss, QuantileMetric])
@pytest.mark.parametrize("alpha", [-1.0, 0.0, 1.0, 2.0, np.nan, np.inf, -np.inf, [0.1, 0.9]])
def test_quantile_rejects_bad_alpha(factory, alpha):
    with pytest.raises(ValueError, match="alpha"):
        factory(alpha=alpha)


@pytest.mark.parametrize("factory", [QuantileLoss, QuantileMetric])
@pytest.mark.parametrize("prediction,y", [
    ([np.nan], [0.0]), ([np.inf], [0.0]), ([0.0], [np.nan]), ([0.0], [-np.inf]),
])
def test_quantile_rejects_nonfinite_inputs(factory, prediction, y):
    with pytest.raises(ValueError, match="Quantile requires finite"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [QuantileLoss, QuantileMetric])
@pytest.mark.parametrize("prediction,y", [([], []), ([0.0, 1.0], [0.0]), ([[0.0]], [0.0]), ([0.0], [[0.0]])])
def test_quantile_rejects_bad_shapes(factory, prediction, y):
    with pytest.raises(ValueError, match="1-D"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [QuantileLoss, QuantileMetric])
def test_quantile_rejects_residual_overflow(factory):
    with pytest.raises(ValueError, match="scale"):
        factory()(np.array([1e308]), _Labels([-1e308]))


def test_quantile_float32_and_no_mutation():
    prediction = np.array([-1e20, 0.0, 1e20], dtype=np.float32)
    y = np.array([1e20, 0.0, -1e20], dtype=np.float32)
    original = prediction.copy()
    prediction.flags.writeable = False
    grad, hess = QuantileLoss(alpha=0.9)(prediction, _Labels(y))
    score = QuantileMetric(alpha=0.9)(prediction, _Labels(y))[1]
    np.testing.assert_allclose(grad, [-0.9, 0, 0.1])
    np.testing.assert_array_equal(hess, np.ones(3))
    np.testing.assert_array_equal(prediction, original)
    assert grad.dtype == hess.dtype == np.float64
    assert score == pytest.approx(2 * float(y[0]) / 3)


def test_quantile_large_representable_mean():
    score = QuantileMetric(alpha=0.1)(np.full(10, 1e308), _Labels(np.zeros(10)))[1]
    assert score == pytest.approx(9e307)


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_quantile_regression_end_to_end(backend, alpha):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (2000, 4))
    # Known conditional alpha-quantile: signal + 0.4 * (2*alpha - 1).
    y = X[:, 0] + 0.5 * X[:, 1] + rng.uniform(-0.4, 0.4, len(X))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    expected_quantile = X_valid[:, 0] + 0.5 * X_valid[:, 1] + 0.4 * (2 * alpha - 1)
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        # Shallow trees with sizeable leaves reduce tail-quantile overfitting.
        model = lgb.train({"objective": QuantileLoss(alpha), "verbosity": -1,
                           "num_leaves": 4, "min_data_in_leaf": 100,
                           "num_threads": 2, "seed": 41114,
                           "learning_rate": 0.05},
                          train, num_boost_round=300, valid_sets=[valid], valid_names=["valid"],
                          feval=QuantileMetric(alpha), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 2, "min_child_weight": 100, "learning_rate": 0.05},
                          train, num_boost_round=300, obj=QuantileLoss(alpha),
                          custom_metric=QuantileMetric(alpha, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"][f"Quantile_alpha{alpha}"]
    assert scores[-1] < scores[0] * 0.65
    assert scores[-1] == pytest.approx(mean_pinball_loss(y_valid, prediction, alpha=alpha), abs=1e-6)
    assert mean_absolute_error(expected_quantile, prediction) < 0.2
    assert abs(np.mean(y_valid <= prediction) - alpha) < 0.1


@pytest.mark.parametrize("alpha", [0.2, 0.6, 0.9])
def test_quantile_constant_fit_near_known_empirical_optimum(alpha):
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 1.0, 3.0, 7.0], 20)
    expected = np.quantile(y, alpha, method="inverted_cdf")
    train = xgb.DMatrix(X, y)
    learning_rate = 0.1
    model = xgb.train({"base_score": 0.0, "learning_rate": learning_rate, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=1000, obj=QuantileLoss(alpha))
    prediction = model.predict(train)
    # Constant-step subgradient boosting oscillates near the kink rather than
    # performing native quantile leaf updates. On this four-point distribution
    # the subgradient jump is 1/4, bounding the local step by learning_rate / 4.
    assert np.max(np.abs(prediction - expected)) <= learning_rate / 4 + 1e-5
    assert mean_pinball_loss(y, prediction, alpha=alpha) <= mean_pinball_loss(y, np.full_like(y, expected), alpha=alpha) + 0.025


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.9])
def test_quantile_metric_matches_xgboost_native_metric(alpha):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (500, 4))
    y = X[:, 0] + rng.normal(0, 0.2, len(X))
    train = xgb.DMatrix(X, y)
    history = {}
    xgb.train({"objective": "reg:quantileerror", "quantile_alpha": alpha,
               "eval_metric": "quantile", "tree_method": "hist", "nthread": 2, "seed": 41114},
              train, num_boost_round=20, custom_metric=QuantileMetric(alpha, XGBoost=True),
              evals=[(train, "train")], evals_result=history, verbose_eval=False)
    np.testing.assert_allclose(history["train"][f"Quantile_alpha{alpha}"],
                               history["train"]["quantile"], atol=1e-6)
