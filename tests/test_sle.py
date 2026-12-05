import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import root_mean_squared_log_error
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import SLELoss
from bokbokbok.eval_metrics.regression import RMSLEMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _reference_loss(prediction, y):
    return 0.5 * (np.log1p(prediction) - np.log1p(y))**2


def test_sle_derivatives_match_finite_differences():
    prediction = np.array([-0.8, -0.25, 0.0, 0.4, 2.0, 10.0, 50.0])
    y = np.array([0.0, 0.5, 0.0, 0.2, 3.0, 1.0, 100.0])
    labels = _Labels(y)
    objective = SLELoss()
    grad, hess = objective(prediction, labels)
    step = 1e-5
    plus = _reference_loss(prediction + step, y)
    minus = _reference_loss(prediction - step, y)
    plus_two = _reference_loss(prediction + 2 * step, y)
    minus_two = _reference_loss(prediction - 2 * step, y)
    numerical_grad = (-plus_two + 8 * plus - 8 * minus + minus_two) / (12 * step)
    numerical_hess = (objective(prediction + step, labels)[0] - objective(prediction - step, labels)[0]) / (2 * step)
    np.testing.assert_allclose(grad, numerical_grad, rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(hess, numerical_hess, rtol=1e-7, atol=1e-10)
    assert grad.shape == hess.shape == prediction.shape
    assert hess[5] < 0  # Preserve true negative curvature for large overpredictions.


@pytest.mark.parametrize("xgboost", [False, True])
def test_rmsle_matches_sklearn_and_contract(xgboost):
    y = np.array([0.0, 0.5, 2.0, 100.0, 10000.0])
    prediction = np.array([0.1, 0.0, 3.0, 80.0, 20000.0])
    result = RMSLEMetric(XGBoost=xgboost)(prediction, _Labels(y))
    assert len(result) == (2 if xgboost else 3)
    assert result[0] == "RMSLE"
    assert result[1] == pytest.approx(root_mean_squared_log_error(y, prediction))
    assert result[1]**2 == pytest.approx(2 * _reference_loss(prediction, y).mean())
    if not xgboost:
        assert result[2] is False


def test_sle_zero_and_perfect_predictions():
    y = np.array([0.0, 1.0, 100.0])
    grad, hess = SLELoss()(y, _Labels(y))
    np.testing.assert_array_equal(grad, np.zeros_like(y))
    np.testing.assert_allclose(hess, 1 / (1 + y)**2)
    assert RMSLEMetric()(y, _Labels(y)) == ("RMSLE", 0.0, False)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sle_domain_guard_is_consistent_and_does_not_mutate(dtype):
    prediction = np.array([-10.0, -1.0, -1 + 1e-8, -0.5, 0.0], dtype=dtype)
    original = prediction.copy()
    prediction.flags.writeable = False
    y = np.zeros(5, dtype=dtype)
    labels = _Labels(y)
    guarded = np.maximum(prediction.astype(float), -1 + 1e-6)
    difference = np.log1p(guarded)
    grad, hess = SLELoss()(prediction, labels)
    np.testing.assert_allclose(grad, difference / (1 + guarded))
    np.testing.assert_allclose(hess, (1 - difference) / (1 + guarded)**2)
    score = RMSLEMetric()(prediction, labels)[1]
    assert score == pytest.approx(np.sqrt(np.mean(difference**2)))
    np.testing.assert_array_equal(prediction, original)
    assert grad.dtype == hess.dtype == np.float64
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(hess)) and np.isfinite(score)
    # Derivatives at the floor are deliberately nonzero, not clipping derivatives.
    assert np.all(grad[:3] < 0)


@pytest.mark.parametrize("factory", [SLELoss, RMSLEMetric])
@pytest.mark.parametrize("y", [[-0.1], [-1.0], [np.nan], [np.inf], [-np.inf]])
def test_sle_rejects_bad_labels(factory, y):
    with pytest.raises(ValueError, match="nonnegative labels"):
        factory()(np.array([0.0]), _Labels(y))


@pytest.mark.parametrize("factory", [SLELoss, RMSLEMetric])
@pytest.mark.parametrize("prediction", [np.nan, np.inf, -np.inf])
def test_sle_rejects_nonfinite_predictions(factory, prediction):
    with pytest.raises(ValueError, match="finite predictions"):
        factory()(np.array([prediction]), _Labels([0.0]))


@pytest.mark.parametrize("factory", [SLELoss, RMSLEMetric])
@pytest.mark.parametrize("prediction,y", [([], []), ([0.0, 1.0], [0.0]), ([[0.0]], [0.0]), ([0.0], [[0.0]])])
def test_sle_rejects_bad_shapes(factory, prediction, y):
    with pytest.raises(ValueError, match="1-D"):
        factory()(np.asarray(prediction), _Labels(y))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_sle_large_finite_values(dtype):
    maximum = np.finfo(dtype).max
    prediction = np.array([maximum, 0.0, maximum], dtype=dtype)
    y = np.array([0.0, maximum, maximum], dtype=dtype)
    grad, hess = SLELoss()(prediction, _Labels(y))
    score = RMSLEMetric()(prediction, _Labels(y))[1]
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(hess)) and np.isfinite(score)
    assert score == pytest.approx(np.log1p(float(maximum)) * np.sqrt(2 / 3))


def _regression_problem():
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (1000, 4))
    y = np.where(X[:, 0] < -0.9, 0.0,
                 np.expm1(1 + 0.6 * X[:, 0] + 0.3 * X[:, 1] + rng.normal(0, 0.04, len(X))))
    return train_test_split(X, y, random_state=41114)


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
def test_sle_regression_end_to_end(backend):
    X_train, X_valid, y_train, y_valid = _regression_problem()
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": SLELoss(), "verbosity": -1, "num_leaves": 15,
                           "num_threads": 2, "seed": 41114, "learning_rate": 0.05},
                          train, num_boost_round=150, valid_sets=[valid], valid_names=["valid"],
                          feval=RMSLEMetric(), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1,
                           "max_depth": 4, "learning_rate": 0.05},
                          train, num_boost_round=150, obj=SLELoss(),
                          custom_metric=RMSLEMetric(XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"]["RMSLE"]
    assert scores[-1] < scores[0] * 0.2
    assert scores[-1] == pytest.approx(RMSLEMetric()(prediction, _Labels(y_valid))[1], abs=1e-6)


def test_sle_matches_xgboost_native_objective():
    rng = np.random.default_rng(41114)
    X = rng.uniform(-1, 1, (500, 4))
    y = np.expm1(0.5 + 0.2 * X[:, 0] + 0.1 * X[:, 1])
    train = xgb.DMatrix(X, y)
    params = {"base_score": 0.5, "learning_rate": 0.05, "max_depth": 3,
              "nthread": 2, "seed": 41114}
    custom = xgb.train(params, train, num_boost_round=30, obj=SLELoss())
    native = xgb.train(dict(params, objective="reg:squaredlogerror"), train, num_boost_round=30)
    np.testing.assert_allclose(custom.predict(train), native.predict(train), rtol=1e-5, atol=1e-6)
