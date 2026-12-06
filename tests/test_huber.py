import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.special import huber
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import HuberLoss
from bokbokbok.eval_metrics.regression import HuberMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _reference_loss(prediction, y, delta):
    return np.array([0.5 * (pred - target)**2 if abs(pred - target) <= delta
                     else delta * (abs(pred - target) - 0.5 * delta)
                     for pred, target in zip(prediction, y)])


@pytest.mark.parametrize("delta", [0.25, 1.0, 2.5])
def test_huber_exact_derivatives_match_finite_differences(delta):
    y = np.arange(5, dtype=float)
    prediction = y + delta * np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    objective = HuberLoss(delta, hessian_floor=0.0)
    grad, hess = objective(prediction, _Labels(y))
    step = delta * 1e-4
    plus = _reference_loss(prediction + step, y, delta)
    minus = _reference_loss(prediction - step, y, delta)
    numerical_grad = (plus - minus) / (2 * step)
    numerical_hess = (objective(prediction + step, _Labels(y))[0] -
                      objective(prediction - step, _Labels(y))[0]) / (2 * step)
    np.testing.assert_allclose(grad, numerical_grad, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(hess, numerical_hess, rtol=1e-7, atol=1e-10)
    np.testing.assert_array_equal(hess, [0, 1, 1, 1, 0])
    assert grad.shape == hess.shape == prediction.shape


@pytest.mark.parametrize("floor", [0.0, 0.01, 1.0, 2.0])
def test_huber_curvature_floor_and_boundaries(floor):
    prediction = np.array([-1.01, -1.0, -0.99, 0.0, 0.99, 1.0, 1.01])
    grad, hess = HuberLoss(hessian_floor=floor)(prediction, _Labels(np.zeros(7)))
    np.testing.assert_allclose(grad, [-1, -1, -0.99, 0, 0.99, 1, 1])
    np.testing.assert_array_equal(hess, np.maximum([0, 1, 1, 1, 1, 1, 0], floor))
    default_grad, default_hess = HuberLoss()(prediction, _Labels(np.zeros(7)))
    np.testing.assert_array_equal(grad, default_grad)
    np.testing.assert_array_equal(default_hess, np.ones(7))


@pytest.mark.parametrize("delta", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("xgboost", [False, True])
def test_huber_metric_definition_and_contract(delta, xgboost):
    prediction = np.array([-5.0, -delta, -0.1, 0.0, delta, 10.0])
    y = np.zeros(6)
    result = HuberMetric(delta, XGBoost=xgboost)(prediction, _Labels(y))
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == f"Huber_delta{delta}"
    assert result[1] == pytest.approx(_reference_loss(prediction, y, delta).mean())
    assert result[1] == pytest.approx(huber(delta, prediction).mean())
    if not xgboost:
        assert result[2] is False


def test_huber_quadratic_limit_and_perfect_predictions():
    y = np.array([-2.0, 0.0, 3.0])
    prediction = np.array([-1.0, 0.5, 1.0])
    grad, hess = HuberLoss(delta=100)(prediction, _Labels(y))
    np.testing.assert_array_equal(grad, prediction - y)
    np.testing.assert_array_equal(hess, np.ones(3))
    assert HuberMetric(delta=100)(prediction, _Labels(y))[1] == pytest.approx(np.mean((prediction - y)**2) / 2)
    assert HuberMetric()(y, _Labels(y)) == ("Huber_delta1.0", 0.0, False)


@pytest.mark.parametrize("factory", [HuberLoss, HuberMetric])
@pytest.mark.parametrize("delta", [0.0, -1.0, np.nan, np.inf, -np.inf, [1.0, 2.0]])
def test_huber_rejects_bad_delta(factory, delta):
    with pytest.raises(ValueError, match="delta"):
        factory(delta=delta)


@pytest.mark.parametrize("floor", [-1.0, np.nan, np.inf, -np.inf, [0.0, 1.0]])
def test_huber_rejects_bad_curvature_floor(floor):
    with pytest.raises(ValueError, match="hessian_floor"):
        HuberLoss(hessian_floor=floor)


@pytest.mark.parametrize("factory", [HuberLoss, HuberMetric])
@pytest.mark.parametrize("prediction,y", [
    ([np.nan], [0.0]), ([np.inf], [0.0]), ([0.0], [np.nan]), ([0.0], [-np.inf]),
])
def test_huber_rejects_nonfinite_inputs(factory, prediction, y):
    with pytest.raises(ValueError, match="finite"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [HuberLoss, HuberMetric])
@pytest.mark.parametrize("prediction,y", [([], []), ([0.0, 1.0], [0.0]), ([[0.0]], [0.0]), ([0.0], [[0.0]])])
def test_huber_rejects_bad_shapes(factory, prediction, y):
    with pytest.raises(ValueError, match="1-D"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("factory", [HuberLoss, HuberMetric])
def test_huber_rejects_residual_overflow(factory):
    with pytest.raises(ValueError, match="scale"):
        factory()(np.array([1e308]), _Labels([-1e308]))


def test_huber_float32_large_errors_and_no_mutation():
    prediction = np.array([-1e20, 0.0, 1e20], dtype=np.float32)
    y = np.array([1e20, 0.0, -1e20], dtype=np.float32)
    original = prediction.copy()
    prediction.flags.writeable = False
    grad, hess = HuberLoss()(prediction, _Labels(y))
    score = HuberMetric()(prediction, _Labels(y))[1]
    np.testing.assert_array_equal(grad, [-1, 0, 1])
    np.testing.assert_array_equal(hess, np.ones(3))
    np.testing.assert_array_equal(prediction, original)
    assert grad.dtype == hess.dtype == np.float64
    assert score == pytest.approx(4 * float(y[0]) / 3)


def test_huber_metric_large_finite_mean_and_overflow():
    # Tail losses are representable even when squaring the errors or summing
    # all losses first would overflow.
    score = HuberMetric()(np.full(10, 1e308), _Labels(np.zeros(10)))[1]
    assert score == pytest.approx(1e308)
    with pytest.raises(ValueError, match="scale"):
        HuberMetric(delta=1e200)(np.array([1e200]), _Labels([0.0]))


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_huber_default_can_learn_when_all_initial_errors_are_in_tails(backend):
    X = np.arange(160, dtype=float).reshape(-1, 1)
    y = np.where(X[:, 0] < 80, -2.0, 2.0)
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X, y, params={"min_data_in_bin": 1})
        model = lgb.train({"objective": HuberLoss(delta=0.5), "verbosity": -1,
                           "num_threads": 2, "learning_rate": 0.2, "num_leaves": 2},
                          train, num_boost_round=100, valid_sets=[train], valid_names=["train"],
                          feval=HuberMetric(delta=0.5), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X)
    else:
        train = xgb.DMatrix(X, y)
        model = xgb.train({"base_score": 0.0, "nthread": 2, "learning_rate": 0.2,
                           "max_depth": 1, "disable_default_eval_metric": 1},
                          train, num_boost_round=100, obj=HuberLoss(delta=0.5),
                          custom_metric=HuberMetric(delta=0.5, XGBoost=True), maximize=False,
                          evals=[(train, "train")], evals_result=history, verbose_eval=False)
        prediction = model.predict(train)
    scores = history["train"]["Huber_delta0.5"]
    assert scores[-1] < scores[0] * 0.01
    assert mean_absolute_error(y, prediction) < 0.01


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_huber_regression_with_outliers_end_to_end(backend):
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (1500, 4))
    y = X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.05, len(X))
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    y_train[::10] += rng.choice([-20, 20], len(y_train[::10]))
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": HuberLoss(delta=0.25), "verbosity": -1, "num_leaves": 15,
                           "num_threads": 2, "seed": 41114, "learning_rate": 0.05},
                          train, num_boost_round=200, valid_sets=[valid], valid_names=["valid"],
                          feval=HuberMetric(delta=0.25), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 4, "learning_rate": 0.05},
                          train, num_boost_round=200, obj=HuberLoss(delta=0.25),
                          custom_metric=HuberMetric(delta=0.25, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"]["Huber_delta0.25"]
    assert scores[-1] < scores[0] * 0.1
    assert scores[-1] == pytest.approx(_reference_loss(prediction, y_valid, 0.25).mean(), abs=1e-6)
    assert mean_absolute_error(y_valid, prediction) < 0.15


def test_huber_matches_lightgbm_native_unit_curvature():
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (600, 4))
    y = X[:, 0] + 0.5 * X[:, 1]
    y[::10] += 5
    train = lgb.Dataset(X, y)
    params = {"verbosity": -1, "num_threads": 2, "num_leaves": 7,
              "learning_rate": 0.05, "boost_from_average": False, "seed": 41114}
    custom = lgb.train(dict(params, objective=HuberLoss(delta=0.7)), train, num_boost_round=30)
    native = lgb.train(dict(params, objective="huber", alpha=0.7), train, num_boost_round=30)
    np.testing.assert_allclose(custom.predict(X), native.predict(X), rtol=1e-6, atol=1e-7)


def test_huber_constant_fit_matches_analytic_robust_optimum():
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 0.0, 0.0, 10.0], 20)
    train = xgb.DMatrix(X, y)
    model = xgb.train({"base_score": 0.0, "learning_rate": 0.2, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=100, obj=HuberLoss())
    # Three quadratic residuals balance one saturated outlier: 3*m - 1 = 0.
    np.testing.assert_allclose(model.predict(train), 1 / 3, rtol=1e-5, atol=1e-5)
    assert 1 / 3 < y.mean()
