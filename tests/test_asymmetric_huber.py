from decimal import Decimal, localcontext

import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.special import huber
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import AsymmetricHuberLoss, HuberLoss, ExpectileLoss
from bokbokbok.eval_metrics.regression import AsymmetricHuberMetric, HuberMetric, ExpectileMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _reference_loss(tau, delta, residual):
    return 2 * np.where(residual <= 0, tau, 1 - tau) * huber(delta, residual)


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("delta", [0.25, 1.0, 3.0])
def test_asymmetric_huber_derivatives_away_from_kinks(tau, delta):
    y = np.arange(6, dtype=float)
    prediction = y + delta * np.array([-2.0, -0.5, -0.1, 0.1, 0.5, 2.0])
    objective = AsymmetricHuberLoss(tau, delta, hessian_floor=0.0)
    grad, hess = objective(prediction, _Labels(y))
    for step in [delta * 1e-4, delta * 1e-5]:
        plus = _reference_loss(tau, delta, prediction + step - y)
        minus = _reference_loss(tau, delta, prediction - step - y)
        numerical_grad = (plus - minus) / (2 * step)
        numerical_hess = (objective(prediction + step, _Labels(y))[0] -
                          objective(prediction - step, _Labels(y))[0]) / (2 * step)
        np.testing.assert_allclose(grad, numerical_grad, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(hess, numerical_hess, rtol=1e-7, atol=1e-10)
    assert grad.shape == hess.shape == prediction.shape


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("floor", [0.0, 0.01, 1.0, 2.0])
def test_asymmetric_huber_curvature_floor_and_kinks(tau, floor):
    prediction = np.array([-1.01, -1.0, -0.99, 0.0, 0.99, 1.0, 1.01])
    labels = _Labels(np.zeros(7))
    grad, hess = AsymmetricHuberLoss(tau, hessian_floor=floor)(prediction, labels)
    factor = 2 * np.where(prediction <= 0, tau, 1 - tau)
    np.testing.assert_allclose(grad, factor * np.clip(prediction, -1, 1))
    np.testing.assert_array_equal(hess, factor * np.maximum([0, 1, 1, 1, 1, 1, 0], floor))
    default_grad, default_hess = AsymmetricHuberLoss(tau)(prediction, labels)
    np.testing.assert_array_equal(grad, default_grad)
    np.testing.assert_array_equal(default_hess, factor)


@pytest.mark.parametrize("delta", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("floor", [0.0, 1.0, 2.0])
def test_asymmetric_huber_half_matches_ordinary_huber(delta, floor):
    prediction = np.array([-5.0, -delta, -0.1, 0.0, delta, 10.0])
    labels = _Labels(np.zeros(6))
    actual = AsymmetricHuberLoss(delta=delta, hessian_floor=floor)(prediction, labels)
    expected = HuberLoss(delta, hessian_floor=floor)(prediction, labels)
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)
    assert AsymmetricHuberMetric(delta=delta)(prediction, labels)[1] == pytest.approx(HuberMetric(delta)(prediction, labels)[1])


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_asymmetric_huber_quadratic_region_matches_expectile(tau):
    prediction = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    labels = _Labels(np.zeros(5))
    actual = AsymmetricHuberLoss(tau, delta=100, hessian_floor=0)(prediction, labels)
    expected = ExpectileLoss(tau)(prediction, labels)
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(a, b, rtol=1e-15)
    assert AsymmetricHuberMetric(tau, delta=100)(prediction, labels)[1] == pytest.approx(ExpectileMetric(tau)(prediction, labels)[1])


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("delta", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("xgboost", [False, True])
def test_asymmetric_huber_metric_contract_and_definition(tau, delta, xgboost):
    prediction = np.array([-5.0, -delta, -0.1, 0.0, delta, 10.0])
    result = AsymmetricHuberMetric(tau, delta, XGBoost=xgboost)(prediction, _Labels(np.zeros(6)))
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == f"AsymmetricHuber_tau{tau}_delta{delta}"
    assert result[1] == pytest.approx(_reference_loss(tau, delta, prediction).mean())
    if not xgboost:
        assert result[2] is False


def test_asymmetric_huber_direction_reflection_and_perfect_predictions():
    labels = _Labels(np.zeros(4))
    prediction = np.array([-5.0, -0.1, 0.1, 5.0])
    left = AsymmetricHuberLoss(tau=0.8, hessian_floor=0)(prediction, labels)
    right = AsymmetricHuberLoss(tau=0.2, hessian_floor=0)(-prediction, labels)
    np.testing.assert_allclose(left[0], -right[0], rtol=1e-14)
    np.testing.assert_allclose(left[1], right[1], rtol=1e-14)
    assert AsymmetricHuberMetric(0.8)(prediction, labels)[1] == pytest.approx(AsymmetricHuberMetric(0.2)(-prediction, labels)[1])
    under = AsymmetricHuberMetric(0.8)(np.array([-2.0]), _Labels([0.0]))[1]
    over = AsymmetricHuberMetric(0.8)(np.array([2.0]), _Labels([0.0]))[1]
    assert under / over == pytest.approx(4.0)
    assert AsymmetricHuberMetric()(np.zeros(4), labels) == ("AsymmetricHuber_tau0.5_delta1.0", 0.0, False)


@pytest.mark.parametrize("factory", [AsymmetricHuberLoss, AsymmetricHuberMetric])
@pytest.mark.parametrize("tau", [-1.0, 0.0, 1.0, 2.0, np.nan, np.inf, -np.inf, [0.1, 0.9]])
def test_asymmetric_huber_rejects_bad_tau(factory, tau):
    with pytest.raises(ValueError, match="tau"):
        factory(tau=tau)


@pytest.mark.parametrize("factory", [AsymmetricHuberLoss, AsymmetricHuberMetric])
@pytest.mark.parametrize("delta", [0.0, -1.0, np.nan, np.inf, -np.inf, [1.0, 2.0]])
def test_asymmetric_huber_rejects_bad_delta(factory, delta):
    with pytest.raises(ValueError, match="delta"):
        factory(delta=delta)


@pytest.mark.parametrize("floor", [-1.0, np.nan, np.inf, -np.inf, [0.0, 1.0]])
def test_asymmetric_huber_rejects_bad_floor(floor):
    with pytest.raises(ValueError, match="hessian_floor"):
        AsymmetricHuberLoss(hessian_floor=floor)


@pytest.mark.parametrize("factory", [AsymmetricHuberLoss, AsymmetricHuberMetric])
@pytest.mark.parametrize("prediction,y", [
    ([np.nan], [0.0]), ([np.inf], [0.0]), ([0.0], [np.nan]), ([0.0], [-np.inf]),
])
def test_asymmetric_huber_rejects_nonfinite_inputs(factory, prediction, y):
    with pytest.raises(ValueError, match="finite"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [AsymmetricHuberLoss, AsymmetricHuberMetric])
@pytest.mark.parametrize("prediction,y", [([], []), ([0.0, 1.0], [0.0]), ([[0.0]], [0.0]), ([0.0], [[0.0]])])
def test_asymmetric_huber_rejects_bad_shapes(factory, prediction, y):
    with pytest.raises(ValueError, match="1-D"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [AsymmetricHuberLoss, AsymmetricHuberMetric])
def test_asymmetric_huber_rejects_residual_overflow(factory):
    with pytest.raises(ValueError, match="scale"):
        factory()(np.array([1e308]), _Labels([-1e308]))


def test_asymmetric_huber_float32_and_no_mutation():
    prediction = np.array([-1e20, 0.0, 1e20], dtype=np.float32)
    y = np.array([1e20, 0.0, -1e20], dtype=np.float32)
    original = prediction.copy()
    prediction.flags.writeable = False
    grad, hess = AsymmetricHuberLoss(tau=0.8)(prediction, _Labels(y))
    np.testing.assert_allclose(grad, [-1.6, 0, 0.4])
    np.testing.assert_allclose(hess, [1.6, 1.6, 0.4])
    assert grad.dtype == hess.dtype == np.float64
    assert AsymmetricHuberMetric(0.8)(prediction, _Labels(y))[1] == pytest.approx(4 * float(y[0]) / 3)
    np.testing.assert_array_equal(prediction, original)


@pytest.mark.parametrize("tau,delta,error", [
    (0.1, 1.0, -1e-12), (0.9, 1.0, 1e-12), (0.5, 1.0, 1e308),
    (0.1, 1.0, -1e308), (0.9, 1.0, -1e308),
    (1e-300, 1e308, -1e200), (1e-300, 1e200, -1e300),
    (1e-300, 1e-200, -1e300), (0.9, 1e-300, -1e308),
    (0.5, 1e308, 1e154), (0.9, 1e308, -1e308),
    (float(np.nextafter(0.0, 1.0)), 1e-300, -1e308),
])
def test_asymmetric_huber_extreme_scales_against_decimal(tau, delta, error):
    with localcontext() as context:
        context.prec = 100
        t, d, e = map(Decimal.from_float, [tau, delta, error])
        weight = t if e <= 0 else 1 - t
        absolute = abs(e)
        base = e*e / 2 if absolute <= d else d * (absolute - d/2)
        expected_loss = float(2 * weight * base)
        expected_grad = float(2 * weight * min(d, max(-d, e)))
        expected_hess = float(2 * weight)  # Default weighted unit surrogate.
    if np.isfinite(expected_grad):
        grad, hess = AsymmetricHuberLoss(tau, delta)(np.array([error]), _Labels([0.0]))
        assert grad[0] == pytest.approx(expected_grad, rel=1e-14, abs=float(np.nextafter(0.0, 1.0)))
        assert hess[0] == pytest.approx(expected_hess, rel=1e-14, abs=0)
    else:
        with pytest.raises(ValueError, match="scale"):
            AsymmetricHuberLoss(tau, delta)(np.array([error]), _Labels([0.0]))
    if np.isfinite(expected_loss):
        score = AsymmetricHuberMetric(tau, delta)(np.array([error]), _Labels([0.0]))[1]
        assert score == pytest.approx(expected_loss, rel=1e-14, abs=float(np.nextafter(0.0, 1.0)))
    else:
        with pytest.raises(ValueError, match="scale"):
            AsymmetricHuberMetric(tau, delta)(np.array([error]), _Labels([0.0]))


def test_asymmetric_huber_large_finite_mean_and_curvature_overflow():
    assert AsymmetricHuberMetric()(np.full(10, 1e308), _Labels(np.zeros(10)))[1] == pytest.approx(1e308)
    with pytest.raises(ValueError, match="scale"):
        AsymmetricHuberLoss(tau=0.9, hessian_floor=1e308)(np.array([-0.1]), _Labels([0.0]))


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("tau", [0.2, 0.8])
def test_asymmetric_huber_default_can_learn_from_tails(backend, tau):
    # LightGBM estimates bin counts as round(hessian * n / sum_hessian), so a
    # single row with weighted curvature below 0.5 would count as zero rows.
    X = np.repeat(np.arange(160, dtype=float), 10).reshape(-1, 1)
    y = np.where(X[:, 0] < 80, -2.0, 2.0)
    if backend == "lightgbm":
        model = lgb.train({"objective": AsymmetricHuberLoss(tau, delta=0.5), "verbosity": -1,
                           "num_threads": 2, "learning_rate": 0.2, "num_leaves": 2},
                          lgb.Dataset(X, y, params={"min_data_in_bin": 1}), num_boost_round=100)
        prediction = model.predict(X)
    else:
        train = xgb.DMatrix(X, y)
        model = xgb.train({"base_score": 0.0, "nthread": 2, "learning_rate": 0.2, "max_depth": 1},
                          train, num_boost_round=100, obj=AsymmetricHuberLoss(tau, delta=0.5))
        prediction = model.predict(train)
    assert mean_absolute_error(y, prediction) < 0.01


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("tau", [0.2, 0.5, 0.8])
def test_asymmetric_huber_outlier_regression_end_to_end(backend, tau):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (1500, 4))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.05, len(X))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    y_train[::10] += rng.choice([-20, 20], len(y_train[::10]))
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": AsymmetricHuberLoss(tau, delta=0.25), "verbosity": -1,
                           "num_leaves": 15, "num_threads": 2, "seed": 41114, "learning_rate": 0.05},
                          train, num_boost_round=200, valid_sets=[valid], valid_names=["valid"],
                          feval=AsymmetricHuberMetric(tau, delta=0.25), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 4, "learning_rate": 0.05},
                          train, num_boost_round=200, obj=AsymmetricHuberLoss(tau, delta=0.25),
                          custom_metric=AsymmetricHuberMetric(tau, delta=0.25, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"][f"AsymmetricHuber_tau{tau}_delta0.25"]
    assert scores[-1] < scores[0] * 0.1
    assert scores[-1] == pytest.approx(_reference_loss(tau, 0.25, prediction - y_valid).mean(), abs=1e-6)
    assert mean_absolute_error(y_valid, prediction) < 0.15


@pytest.mark.parametrize("tau", [0.2, 0.5, 0.7])
def test_asymmetric_huber_constant_fit_matches_analytic_location(tau):
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 0.0, 0.0, 10.0], 20)
    # Three quadratic overpredictions balance one saturated underprediction.
    expected = tau / (3 * (1 - tau))
    train = xgb.DMatrix(X, y)
    model = xgb.train({"base_score": 0.0, "learning_rate": 0.2, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=200, obj=AsymmetricHuberLoss(tau))
    np.testing.assert_allclose(model.predict(train), expected, rtol=1e-5, atol=1e-5)
    assert expected < y.mean()
