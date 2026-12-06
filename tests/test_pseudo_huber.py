from decimal import Decimal, localcontext

import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import brentq
from scipy.special import pseudo_huber
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import PseudoHuberLoss
from bokbokbok.eval_metrics.regression import PseudoHuberMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


@pytest.mark.parametrize("delta", [0.25, 1.0, 3.0])
def test_pseudo_huber_derivatives_match_finite_differences(delta):
    y = np.arange(7, dtype=float)
    prediction = y + delta * np.array([-4.0, -1.0, -0.5, 0.0, 0.5, 1.0, 4.0])
    objective = PseudoHuberLoss(delta)
    grad, hess = objective(prediction, _Labels(y))
    step = delta * 1e-5
    plus = pseudo_huber(delta, prediction + step - y)
    minus = pseudo_huber(delta, prediction - step - y)
    numerical_grad = (plus - minus) / (2 * step)
    numerical_hess = (objective(prediction + step, _Labels(y))[0] -
                      objective(prediction - step, _Labels(y))[0]) / (2 * step)
    np.testing.assert_allclose(grad, numerical_grad, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(hess, numerical_hess, rtol=1e-7, atol=1e-10)
    assert grad.shape == hess.shape == prediction.shape
    assert np.all(hess > 0) and np.all(hess <= 1)
    assert np.all(np.abs(grad) < delta)


@pytest.mark.parametrize("delta", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("xgboost", [False, True])
def test_pseudo_huber_metric_matches_scipy(delta, xgboost):
    prediction = np.array([-5.0, -delta, -0.1, 0.0, delta, 10.0])
    y = np.zeros(6)
    result = PseudoHuberMetric(delta, XGBoost=xgboost)(prediction, _Labels(y))
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == f"PseudoHuber_delta{delta}"
    assert result[1] == pytest.approx(pseudo_huber(delta, prediction).mean())
    if not xgboost:
        assert result[2] is False


def test_pseudo_huber_smooth_at_delta_and_distinct_from_huber():
    prediction = np.array([-1.0, 0.0, 1.0])
    grad, hess = PseudoHuberLoss()(prediction, _Labels(np.zeros(3)))
    np.testing.assert_allclose(grad, prediction / np.sqrt(1 + prediction**2))
    np.testing.assert_allclose(hess, (1 + prediction**2)**-1.5)
    assert PseudoHuberMetric()(np.array([1.0]), _Labels([0.0]))[1] == pytest.approx(np.sqrt(2) - 1)
    assert PseudoHuberMetric()(np.zeros(3), _Labels(np.zeros(3))) == ("PseudoHuber_delta1.0", 0.0, False)
    for sign in [-1, 1]:
        below = PseudoHuberLoss()(np.array([sign * (1 - 1e-8)]), _Labels([0.0]))
        above = PseudoHuberLoss()(np.array([sign * (1 + 1e-8)]), _Labels([0.0]))
        for a, b in zip(below, above):
            np.testing.assert_allclose(a, b, rtol=1e-7)


def test_pseudo_huber_quadratic_limit():
    prediction = np.array([-2.0, 0.0, 3.0])
    labels = _Labels(np.zeros(3))
    grad, hess = PseudoHuberLoss(delta=1e12)(prediction, labels)
    np.testing.assert_allclose(grad, prediction, rtol=1e-14)
    np.testing.assert_allclose(hess, np.ones(3), rtol=1e-14)
    assert PseudoHuberMetric(delta=1e12)(prediction, labels)[1] == pytest.approx(np.mean(prediction**2) / 2)


@pytest.mark.parametrize("delta,error", [
    (1.0, 1e-12), (1.0, -1e-12), (1.0, 1e200),
    (1e-200, 1e200), (1e200, 1e-100), (1e200, 1.0),
    (1e-200, 1e-200), (1e200, -1e200),
    (1.0, 1e308), (1e308, 1.0),
])
def test_pseudo_huber_extreme_scales_against_decimal(delta, error):
    with localcontext() as context:
        context.prec = 100
        d = Decimal.from_float(delta)
        e = Decimal.from_float(error)
        norm = (d*d + e*e).sqrt()
        expected_grad = float(d * e / norm)
        expected_hess = float((d / norm)**3)
        expected_loss = float(d * e * e / (norm + d))
    grad, hess = PseudoHuberLoss(delta)(np.array([error]), _Labels([0.0]))
    assert grad[0] == pytest.approx(expected_grad, rel=1e-14, abs=0)
    assert hess[0] == pytest.approx(expected_hess, rel=1e-14, abs=0)
    if np.isfinite(expected_loss):
        score = PseudoHuberMetric(delta)(np.array([error]), _Labels([0.0]))[1]
        assert score == pytest.approx(expected_loss, rel=1e-14, abs=0)
    else:
        with pytest.raises(ValueError, match="scale"):
            PseudoHuberMetric(delta)(np.array([error]), _Labels([0.0]))


@pytest.mark.parametrize("factory", [PseudoHuberLoss, PseudoHuberMetric])
@pytest.mark.parametrize("delta", [0.0, -1.0, np.nan, np.inf, -np.inf, [1.0, 2.0]])
def test_pseudo_huber_rejects_bad_delta(factory, delta):
    with pytest.raises(ValueError, match="delta"):
        factory(delta=delta)


@pytest.mark.parametrize("factory", [PseudoHuberLoss, PseudoHuberMetric])
@pytest.mark.parametrize("prediction,y", [
    ([np.nan], [0.0]), ([np.inf], [0.0]), ([0.0], [np.nan]), ([0.0], [-np.inf]),
])
def test_pseudo_huber_rejects_nonfinite_inputs(factory, prediction, y):
    with pytest.raises(ValueError, match="Pseudo-Huber requires finite"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [PseudoHuberLoss, PseudoHuberMetric])
@pytest.mark.parametrize("prediction,y", [([], []), ([0.0, 1.0], [0.0]), ([[0.0]], [0.0]), ([0.0], [[0.0]])])
def test_pseudo_huber_rejects_bad_shapes(factory, prediction, y):
    with pytest.raises(ValueError, match="1-D"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [PseudoHuberLoss, PseudoHuberMetric])
def test_pseudo_huber_rejects_residual_overflow(factory):
    with pytest.raises(ValueError, match="scale"):
        factory()(np.array([1e308]), _Labels([-1e308]))


def test_pseudo_huber_float32_and_no_mutation():
    prediction = np.array([-1e20, 0.0, 1e20], dtype=np.float32)
    y = np.array([1e20, 0.0, -1e20], dtype=np.float32)
    original = prediction.copy()
    prediction.flags.writeable = False
    grad, hess = PseudoHuberLoss()(prediction, _Labels(y))
    score = PseudoHuberMetric()(prediction, _Labels(y))[1]
    np.testing.assert_allclose(grad, [-1, 0, 1])
    np.testing.assert_array_equal(prediction, original)
    assert grad.dtype == hess.dtype == np.float64
    assert np.all(hess > 0)
    assert score == pytest.approx(4 * float(y[0]) / 3)


def test_pseudo_huber_metric_large_finite_mean_and_overflow():
    score = PseudoHuberMetric()(np.full(10, 1e308), _Labels(np.zeros(10)))[1]
    assert score == pytest.approx(1e308)
    with pytest.raises(ValueError, match="scale"):
        PseudoHuberMetric(delta=1e200)(np.array([1e200]), _Labels([0.0]))


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_pseudo_huber_default_can_learn_from_tail_errors(backend):
    X = np.arange(160, dtype=float).reshape(-1, 1)
    y = np.where(X[:, 0] < 80, -2.0, 2.0)
    if backend == "lightgbm":
        train = lgb.Dataset(X, y, params={"min_data_in_bin": 1})
        model = lgb.train({"objective": PseudoHuberLoss(), "verbosity": -1,
                           "num_threads": 2, "learning_rate": 0.1, "num_leaves": 2},
                          train, num_boost_round=100)
        prediction = model.predict(X)
    else:
        train = xgb.DMatrix(X, y)
        model = xgb.train({"base_score": 0.0, "nthread": 2, "learning_rate": 0.1,
                           "max_depth": 1},
                          train, num_boost_round=100, obj=PseudoHuberLoss())
        prediction = model.predict(train)
    assert mean_absolute_error(y, prediction) < 0.01


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_pseudo_huber_regression_with_outliers_end_to_end(backend):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (1500, 4))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.05, len(X))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    y_train[::10] += rng.choice([-20, 20], len(y_train[::10]))
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": PseudoHuberLoss(delta=0.25), "verbosity": -1,
                           "num_leaves": 15, "num_threads": 2, "seed": 41114,
                           "learning_rate": 0.05, "max_delta_step": 1.0},
                          train, num_boost_round=200, valid_sets=[valid], valid_names=["valid"],
                          feval=PseudoHuberMetric(delta=0.25), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 4, "learning_rate": 0.05, "max_delta_step": 1.0},
                          train, num_boost_round=200, obj=PseudoHuberLoss(delta=0.25),
                          custom_metric=PseudoHuberMetric(delta=0.25, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"]["PseudoHuber_delta0.25"]
    assert scores[-1] < scores[0] * 0.1
    assert scores[-1] == pytest.approx(pseudo_huber(0.25, prediction - y_valid).mean(), abs=1e-6)
    assert mean_absolute_error(y_valid, prediction) < 0.15


@pytest.mark.parametrize("delta", [0.5, 1.0])
def test_pseudo_huber_matches_xgboost_native_objective(delta):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (600, 4))
    y = X[:, 0] + 0.5 * X[:, 1]
    train = xgb.DMatrix(X, y)
    params = {"base_score": 0.0, "learning_rate": 0.05, "max_depth": 3,
              "max_delta_step": 1.0, "nthread": 2, "seed": 41114}
    custom = xgb.train(params, train, num_boost_round=30, obj=PseudoHuberLoss(delta))
    native = xgb.train(dict(params, objective="reg:pseudohubererror", huber_slope=delta),
                       train, num_boost_round=30)
    np.testing.assert_allclose(custom.predict(train), native.predict(train), rtol=1e-5, atol=1e-6)


def test_pseudo_huber_constant_fit_matches_independent_optimum():
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 0.0, 0.0, 10.0], 20)
    expected = brentq(lambda m: 3 * m / np.sqrt(1 + m*m) +
                      (m - 10) / np.sqrt(1 + (m - 10)**2), 0.0, 1.0)
    train = xgb.DMatrix(X, y)
    model = xgb.train({"base_score": 0.0, "learning_rate": 0.2, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=100, obj=PseudoHuberLoss())
    np.testing.assert_allclose(model.predict(train), expected, rtol=1e-5, atol=1e-5)
    assert expected < y.mean()
