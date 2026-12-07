from decimal import Decimal, localcontext

import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.optimize import brentq
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import FairLoss
from bokbokbok.eval_metrics.regression import FairMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _fair_reference(c, residual):
    absolute = np.abs(residual)
    return c * absolute - c*c * np.log1p(absolute / c)


@pytest.mark.parametrize("c", [0.25, 1.0, 3.0])
def test_fair_derivatives_match_independent_finite_differences(c):
    y = np.arange(7, dtype=float)
    prediction = y + c * np.array([-4.0, -1.0, -0.5, 0.0, 0.5, 1.0, 4.0])
    objective = FairLoss(c)
    grad, hess = objective(prediction, _Labels(y))
    # Refine the step to check the numerical differentiation itself.
    for step in [c * 1e-4, c * 1e-5]:
        plus = _fair_reference(c, prediction + step - y)
        minus = _fair_reference(c, prediction - step - y)
        numerical_grad = (plus - minus) / (2 * step)
        numerical_hess = (objective(prediction + step, _Labels(y))[0] -
                          objective(prediction - step, _Labels(y))[0]) / (2 * step)
        np.testing.assert_allclose(grad, numerical_grad, rtol=1e-7, atol=1e-10)
        # At zero the finite-difference error is O(step), since Fair is C2, not C3.
        np.testing.assert_allclose(hess, numerical_hess, rtol=1.1e-4, atol=1e-10)
    assert grad.shape == hess.shape == prediction.shape
    assert np.all(hess > 0) and np.all(hess <= 1)
    assert np.all(np.abs(grad) < c)


@pytest.mark.parametrize("c", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("xgboost", [False, True])
def test_fair_metric_matches_definition(c, xgboost):
    prediction = np.array([-5.0, -c, -0.1, 0.0, c, 10.0])
    result = FairMetric(c, XGBoost=xgboost)(prediction, _Labels(np.zeros(6)))
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == f"Fair_c{c}"
    assert result[1] == pytest.approx(_fair_reference(c, prediction).mean())
    if not xgboost:
        assert result[2] is False


def test_fair_origin_symmetry_and_scale():
    prediction = np.array([-1.0, 0.0, 1.0])
    grad, hess = FairLoss()(prediction, _Labels(np.zeros(3)))
    np.testing.assert_array_equal(grad, [-0.5, 0, 0.5])
    np.testing.assert_array_equal(hess, [0.25, 1.0, 0.25])
    assert FairMetric()(np.array([1.0]), _Labels([0.0]))[1] == pytest.approx(1 - np.log(2))
    assert FairMetric()(np.zeros(3), _Labels(np.zeros(3))) == ("Fair_c1.0", 0.0, False)
    for c in [0.25, 1.0, 3.0]:
        positive = FairLoss(c)(np.array([0.01, 1.0, 100.0]), _Labels(np.zeros(3)))
        negative = FairLoss(c)(np.array([-0.01, -1.0, -100.0]), _Labels(np.zeros(3)))
        np.testing.assert_array_equal(positive[0], -negative[0])
        np.testing.assert_array_equal(positive[1], negative[1])


def test_fair_quadratic_limit():
    prediction = np.array([-2.0, 0.0, 3.0])
    labels = _Labels(np.zeros(3))
    grad, hess = FairLoss(c=1e12)(prediction, labels)
    np.testing.assert_allclose(grad, prediction, rtol=3e-12)
    # Finite-c deviation is at most 2*abs(e)/c, plus float64 rounding.
    np.testing.assert_allclose(hess, np.ones(3), rtol=6e-12, atol=2 * np.finfo(float).eps)
    assert FairMetric(c=1e12)(prediction, labels)[1] == pytest.approx(np.mean(prediction**2) / 2)


@pytest.mark.parametrize("c,error", [
    (1.0, 1e-12), (1.0, -1e-12), (1.0, 0.125 * (1 - 1e-10)),
    (1.0, 0.125), (1.0, 0.125 * (1 + 1e-10)), (1.0, 1.0),
    (1.0, 1 + 1e-10), (1.0, 1e200), (1e-200, 1e200),
    (1e200, 1e-100), (1e200, 1.0), (1e-200, 1e-200),
    (1e200, -1e200), (1.0, 1e308), (1e308, 1.0),
    (1e308, 1e308), (1e308, 1e154), (1e-308, 1e308),
    (float(np.nextafter(0.0, 1.0)), 1.0),
    (float(np.nextafter(0.0, 1.0)), float(np.nextafter(0.0, 1.0))),
    (float(np.finfo(float).max), float(np.finfo(float).max)),
])
def test_fair_extreme_scales_against_decimal(c, error):
    with localcontext() as context:
        # Direct, high-precision definition, including ratios far below float64.
        context.prec = 1400
        scale = Decimal.from_float(c)
        e = Decimal.from_float(error)
        absolute = abs(e)
        expected_grad = float(scale * e / (scale + absolute))
        expected_hess = float((scale / (scale + absolute))**2)
        expected_loss = float(scale*absolute - scale*scale * (1 + absolute / scale).ln())
    grad, hess = FairLoss(c)(np.array([error]), _Labels([0.0]))
    assert grad[0] == pytest.approx(expected_grad, rel=1e-14, abs=0)
    assert hess[0] == pytest.approx(expected_hess, rel=1e-14, abs=0)
    if np.isfinite(expected_loss):
        assert FairMetric(c)(np.array([error]), _Labels([0.0]))[1] == pytest.approx(expected_loss, rel=1e-14, abs=0)
    else:
        with pytest.raises(ValueError, match="scale"):
            FairMetric(c)(np.array([error]), _Labels([0.0]))


@pytest.mark.parametrize("factory", [FairLoss, FairMetric])
@pytest.mark.parametrize("c", [0.0, -1.0, np.nan, np.inf, -np.inf, [1.0, 2.0]])
def test_fair_rejects_bad_c(factory, c):
    with pytest.raises(ValueError, match="c"):
        factory(c=c)


@pytest.mark.parametrize("factory", [FairLoss, FairMetric])
@pytest.mark.parametrize("prediction,y", [
    ([np.nan], [0.0]), ([np.inf], [0.0]), ([0.0], [np.nan]), ([0.0], [-np.inf]),
])
def test_fair_rejects_nonfinite_inputs(factory, prediction, y):
    with pytest.raises(ValueError, match="Fair requires finite"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [FairLoss, FairMetric])
@pytest.mark.parametrize("prediction,y", [([], []), ([0.0, 1.0], [0.0]), ([[0.0]], [0.0]), ([0.0], [[0.0]])])
def test_fair_rejects_bad_shapes(factory, prediction, y):
    with pytest.raises(ValueError, match="1-D"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [FairLoss, FairMetric])
def test_fair_rejects_residual_overflow(factory):
    with pytest.raises(ValueError, match="scale"):
        factory()(np.array([1e308]), _Labels([-1e308]))


def test_fair_float32_and_no_mutation():
    prediction = np.array([-1e20, 0.0, 1e20], dtype=np.float32)
    y = np.array([1e20, 0.0, -1e20], dtype=np.float32)
    original = prediction.copy()
    prediction.flags.writeable = False
    grad, hess = FairLoss()(prediction, _Labels(y))
    score = FairMetric()(prediction, _Labels(y))[1]
    np.testing.assert_allclose(grad, [-1, 0, 1])
    np.testing.assert_array_equal(prediction, original)
    assert grad.dtype == hess.dtype == np.float64
    assert np.all(hess > 0)
    assert score == pytest.approx(4 * float(y[0]) / 3)


def test_fair_metric_large_finite_mean_and_overflow():
    score = FairMetric()(np.full(10, 1e308), _Labels(np.zeros(10)))[1]
    assert score == pytest.approx(1e308)
    with pytest.raises(ValueError, match="scale"):
        FairMetric(c=1e200)(np.array([1e200]), _Labels([0.0]))


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_fair_default_can_learn_from_tail_errors(backend):
    X = np.arange(160, dtype=float).reshape(-1, 1)
    y = np.where(X[:, 0] < 80, -2.0, 2.0)
    if backend == "lightgbm":
        train = lgb.Dataset(X, y, params={"min_data_in_bin": 1})
        model = lgb.train({"objective": FairLoss(), "verbosity": -1,
                           "num_threads": 2, "learning_rate": 0.1, "num_leaves": 2},
                          train, num_boost_round=100)
        prediction = model.predict(X)
    else:
        train = xgb.DMatrix(X, y)
        model = xgb.train({"base_score": 0.0, "nthread": 2, "learning_rate": 0.1,
                           "max_depth": 1},
                          train, num_boost_round=100, obj=FairLoss())
        prediction = model.predict(train)
    assert mean_absolute_error(y, prediction) < 0.01


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_fair_regression_with_outliers_end_to_end(backend):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (1500, 4))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.05, len(X))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    y_train[::10] += rng.choice([-20, 20], len(y_train[::10]))
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": FairLoss(c=0.25), "verbosity": -1,
                           "num_leaves": 15, "num_threads": 2, "seed": 41114,
                           "learning_rate": 0.05, "max_delta_step": 1.0},
                          train, num_boost_round=200, valid_sets=[valid], valid_names=["valid"],
                          feval=FairMetric(c=0.25), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 4, "learning_rate": 0.05, "max_delta_step": 1.0},
                          train, num_boost_round=200, obj=FairLoss(c=0.25),
                          custom_metric=FairMetric(c=0.25, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"]["Fair_c0.25"]
    assert scores[-1] < scores[0] * 0.1
    assert scores[-1] == pytest.approx(_fair_reference(0.25, prediction - y_valid).mean(), abs=1e-6)
    assert mean_absolute_error(y_valid, prediction) < 0.15


@pytest.mark.parametrize("c", [0.5, 1.0, 3.0])
def test_fair_matches_lightgbm_native_objective_and_metric(c):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (600, 4))
    y = X[:, 0] + 0.5 * X[:, 1]
    train = lgb.Dataset(X, y)
    params = {"boost_from_average": False, "learning_rate": 0.05, "num_leaves": 7,
              "max_delta_step": 1.0, "num_threads": 2, "seed": 41114, "verbosity": -1}
    custom = lgb.train(dict(params, objective=FairLoss(c)), train, num_boost_round=30)
    history = {}
    native = lgb.train(dict(params, objective="fair", fair_c=c, metric="fair"),
                       train, num_boost_round=30, feval=FairMetric(c),
                       valid_sets=[train], valid_names=["train"],
                       callbacks=[lgb.record_evaluation(history)])
    np.testing.assert_allclose(custom.predict(X), native.predict(X), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(history["train"][f"Fair_c{c}"], history["train"]["fair"], rtol=1e-10, atol=1e-12)


def test_fair_constant_fit_matches_independent_optimum():
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 0.0, 0.0, 10.0], 20)
    expected = brentq(lambda m: 3 * m / (1 + m) + (m - 10) / (1 + abs(m - 10)), 0.0, 1.0)
    train = xgb.DMatrix(X, y)
    model = xgb.train({"base_score": 0.0, "learning_rate": 0.2, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=100, obj=FairLoss())
    np.testing.assert_allclose(model.predict(train), expected, rtol=1e-5, atol=1e-5)
    assert expected < y.mean()
