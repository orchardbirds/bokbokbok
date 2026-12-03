from decimal import Decimal, localcontext

import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import LINEXLoss
from bokbokbok.eval_metrics.regression import LINEXMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _reference_loss(prediction, y, a):
    t = a * (prediction - y)
    return np.exp(t) - t - 1


@pytest.mark.parametrize("a", [-2.0, -0.5, 0.1, 1.0, 2.0])
def test_linex_derivatives(a):
    y = np.array([-1.0, 0.0, 0.5, 1.0])
    prediction = np.array([-1.5, 0.0, 0.7, 2.0])
    grad, hess = LINEXLoss(a)(prediction, _Labels(y))
    step = 1e-4
    plus = _reference_loss(prediction + step, y, a)
    minus = _reference_loss(prediction - step, y, a)
    center = _reference_loss(prediction, y, a)
    # A five-point stencil removes the cubic-term bias at exactly zero error.
    plus_two = _reference_loss(prediction + 2 * step, y, a)
    minus_two = _reference_loss(prediction - 2 * step, y, a)
    numerical_grad = (-plus_two + 8 * plus - 8 * minus + minus_two) / (12 * step)
    np.testing.assert_allclose(grad, numerical_grad, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(hess, (plus - 2 * center + minus) / step**2, rtol=5e-6, atol=1e-7)
    assert grad.shape == hess.shape == prediction.shape
    assert np.all(hess > 0)


@pytest.mark.parametrize("factory", [LINEXLoss, LINEXMetric])
@pytest.mark.parametrize("a", [0.0, np.nan, np.inf, -np.inf, [1.0, 2.0]])
def test_linex_rejects_invalid_a(factory, a):
    with pytest.raises(ValueError, match="finite, nonzero scalar"):
        factory(a=a)


@pytest.mark.parametrize("xgboost", [False, True])
@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_linex_metric_definition_and_contract(a, xgboost):
    prediction = np.array([-1.0, 0.0, 2.0])
    labels = _Labels([0.0, 0.0, 0.0])
    result = LINEXMetric(a, XGBoost=xgboost)(prediction, labels)
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == f"LINEX_a{a}"
    assert result[1] == pytest.approx(_reference_loss(prediction, labels.y, a).mean())
    if not xgboost:
        assert result[2] is False


def test_linex_defaults_zero_and_asymmetry():
    labels = _Labels([0.0, 0.0, 0.0])
    prediction = np.array([-1.0, 0.0, 1.0])
    grad, hess = LINEXLoss()(prediction, labels)
    np.testing.assert_allclose(grad, np.exp(prediction) - 1)
    np.testing.assert_allclose(hess, np.exp(prediction))
    assert LINEXMetric()(np.zeros(3), labels) == ("LINEX_a1.0", 0.0, False)
    assert LINEXMetric()(np.array([1.0]), _Labels([0.0]))[1] > LINEXMetric()(np.array([-1.0]), _Labels([0.0]))[1]
    opposite_grad, opposite_hess = LINEXLoss(-1.0)(-prediction, labels)
    np.testing.assert_allclose(grad, -opposite_grad)
    np.testing.assert_allclose(hess, opposite_hess)


@pytest.mark.parametrize("t", [-1e-12, 1e-12, -1e-6, 1e-6, -0.000999, 0.000999, -0.001, 0.001])
def test_linex_metric_small_errors_against_decimal(t):
    with localcontext() as context:
        context.prec = 80
        value = Decimal.from_float(t)
        expected = float(value.exp() - value - 1)
    score = LINEXMetric()(np.array([t]), _Labels([0.0]))[1]
    assert score > 0
    assert score == pytest.approx(expected, rel=5e-13, abs=0)


def test_linex_float32_and_large_representable_errors():
    prediction = np.array([-1000.0, 100.0, 0.0], dtype=np.float32)
    labels = _Labels(np.zeros(3, dtype=np.float32))
    grad, hess = LINEXLoss()(prediction, labels)
    score = LINEXMetric()(prediction, labels)[1]
    assert grad.dtype == hess.dtype == np.float64
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(hess)) and np.isfinite(score)
    assert grad[0] == -1 and hess[0] == 0
    assert score == pytest.approx((999 + np.exp(100) - 101) / 3)
    # Each loss is finite even though summing before averaging would overflow.
    score = LINEXMetric()(np.full(10, 709.0), _Labels(np.zeros(10)))[1]
    assert score == pytest.approx(np.exp(709.0))


@pytest.mark.parametrize("factory", [LINEXLoss, LINEXMetric])
@pytest.mark.parametrize("prediction,y,a", [
    ([1000.0], [0.0], 1.0),
    ([-1000.0], [0.0], -1.0),
    ([np.nan], [0.0], 1.0),
    ([np.inf], [0.0], 1.0),
    ([1e308], [-1e308], 1.0),
])
def test_linex_nonfinite_calculations_raise(factory, prediction, y, a):
    with pytest.raises(ValueError, match="scale targets"):
        factory(a)(np.array(prediction), _Labels(y))


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_linex_constant_fit_matches_analytic_optimum(a):
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 0.0, 0.0, 1.0], 20)
    expected = -np.log(np.mean(np.exp(-a * y))) / a
    train = xgb.DMatrix(X, y)
    model = xgb.train({"base_score": 0.0, "learning_rate": 0.2, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=100, obj=LINEXLoss(a))
    np.testing.assert_allclose(model.predict(train), expected, rtol=1e-5, atol=1e-5)
    grad, _ = LINEXLoss(a)(np.full_like(y, expected), _Labels(y))
    assert grad.sum() == pytest.approx(0, abs=1e-12)
    assert (expected < y.mean()) if a > 0 else (expected > y.mean())


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_linex_regression_end_to_end(backend, a):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (1000, 4))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.1, len(X))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": LINEXLoss(a), "verbosity": -1, "num_leaves": 15,
                           "num_threads": 2, "seed": 41114, "learning_rate": 0.05},
                          train, num_boost_round=100, valid_sets=[valid], valid_names=["valid"],
                          feval=LINEXMetric(a), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 4, "learning_rate": 0.05},
                          train, num_boost_round=100, obj=LINEXLoss(a),
                          custom_metric=LINEXMetric(a, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"][f"LINEX_a{a}"]
    assert scores[-1] < scores[0] * 0.2
    assert scores[-1] == pytest.approx(_reference_loss(prediction, y_valid, a).mean(), rel=2e-4)
