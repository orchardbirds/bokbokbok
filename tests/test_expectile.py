import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.stats import expectile
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.regression import ExpectileLoss
from bokbokbok.eval_metrics.regression import ExpectileMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y)

    def get_label(self):
        return self.y


def _reference_loss(prediction, y, tau):
    return np.array([tau * (target - pred)**2 if target >= pred else (1 - tau) * (target - pred)**2
                     for pred, target in zip(prediction, y)])


@pytest.mark.parametrize("tau", [0.01, 0.2, 0.5, 0.8, 0.99])
def test_expectile_derivatives(tau):
    y = np.array([-3.0, 0.0, 2.0, 5.0])
    prediction = np.array([-4.5, 0.5, -1.0, 9.0])
    grad, hess = ExpectileLoss(tau)(prediction, _Labels(y))
    step = 1e-4
    plus = _reference_loss(prediction + step, y, tau)
    minus = _reference_loss(prediction - step, y, tau)
    center = _reference_loss(prediction, y, tau)
    np.testing.assert_allclose(grad, (plus - minus) / (2 * step), rtol=1e-7)
    np.testing.assert_allclose(hess, (plus - 2 * center + minus) / step**2, rtol=2e-6)
    assert grad.shape == hess.shape == prediction.shape
    assert np.all(hess > 0)


@pytest.mark.parametrize("factory", [ExpectileLoss, ExpectileMetric])
@pytest.mark.parametrize("tau", [-1.0, 0.0, 1.0, 2.0, np.nan, np.inf, -np.inf])
def test_expectile_rejects_invalid_tau(factory, tau):
    with pytest.raises(ValueError, match="tau"):
        factory(tau=tau)


def test_expectile_default_is_half_squared_error():
    y = np.array([-2.0, 0.0, 4.0])
    prediction = np.array([1.0, 0.0, 2.0])
    grad, hess = ExpectileLoss()(prediction, _Labels(y))
    np.testing.assert_array_equal(grad, prediction - y)
    np.testing.assert_array_equal(hess, np.ones_like(y))
    name, score, higher_is_better = ExpectileMetric()(prediction, _Labels(y))
    assert name == "Expectile_tau0.5"
    assert score == pytest.approx(np.mean((prediction - y)**2) / 2)
    assert higher_is_better is False


@pytest.mark.parametrize("tau", [0.2, 0.8])
@pytest.mark.parametrize("xgboost", [False, True])
def test_expectile_metric_and_direction(tau, xgboost):
    labels = _Labels([0.0, 0.0, 0.0])
    result = ExpectileMetric(tau, XGBoost=xgboost)(np.array([-2.0, 1.0, 0.0]), labels)
    assert len(result) == (2 if xgboost else 3)
    assert result[1] == pytest.approx((tau * 4 + 1 - tau) / 3)
    grad, hess = ExpectileLoss(tau)(np.array([-1.0, 1.0, 0.0]), labels)
    np.testing.assert_allclose(grad, [-2 * tau, 2 * (1 - tau), 0])
    np.testing.assert_allclose(hess, [2 * tau, 2 * (1 - tau), 2 * tau])


def test_expectile_float32_large_residuals():
    prediction = np.array([-1e20, 1e20, 0], dtype=np.float32)
    labels = _Labels(np.array([1e20, -1e20, 0], dtype=np.float32))
    grad, hess = ExpectileLoss(0.8)(prediction, labels)
    _, score = ExpectileMetric(0.8, XGBoost=True)(prediction, labels)
    assert grad.dtype == hess.dtype == np.float64
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(hess)) and np.isfinite(score)
    expected = _reference_loss(prediction.astype(float), labels.y.astype(float), 0.8).mean()
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_expectile_constant_fit_matches_scipy(tau):
    # Every feature value has the same skewed target distribution.
    X = np.repeat(np.arange(20, dtype=float), 4).reshape(-1, 1)
    y = np.tile([0.0, 0.0, 0.0, 4.0], 20)
    expected = expectile(y, alpha=tau)
    # XGBoost can fit intercept-only trees. LightGBM stops when there is no
    # positive-gain split, so its training is covered on informative features below.
    train = xgb.DMatrix(X, y)
    model = xgb.train({"base_score": 0.0, "learning_rate": 0.2, "nthread": 2,
                       "lambda": 0.0, "max_depth": 1},
                      train, num_boost_round=100, obj=ExpectileLoss(tau))
    prediction = model.predict(train)
    np.testing.assert_allclose(prediction, expected, rtol=1e-5, atol=1e-5)
    grad, _ = ExpectileLoss(tau)(np.full_like(y, expected), _Labels(y))
    assert grad.sum() == pytest.approx(0, abs=1e-12)
    # The upper expectile is not the 90th percentile (4.0) on these targets.
    if tau == 0.9:
        assert expected == pytest.approx(3.0)


@pytest.mark.parametrize("backend", ["lightgbm", "xgboost"])
@pytest.mark.parametrize("tau", [0.2, 0.8])
def test_expectile_regression_end_to_end(backend, tau):
    X, y = make_regression(n_samples=1000, n_features=6, n_informative=4, noise=10, random_state=41114)
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, random_state=41114)
    history = {}
    if backend == "lightgbm":
        train = lgb.Dataset(X_train, y_train)
        valid = lgb.Dataset(X_valid, y_valid, reference=train)
        model = lgb.train({"objective": ExpectileLoss(tau), "verbosity": -1,
                           "num_threads": 2, "seed": 41114},
                          train, num_boost_round=100, valid_sets=[valid], valid_names=["valid"],
                          feval=ExpectileMetric(tau), callbacks=[lgb.record_evaluation(history)])
        prediction = model.predict(X_valid)
    else:
        train = xgb.DMatrix(X_train, y_train)
        valid = xgb.DMatrix(X_valid, y_valid)
        model = xgb.train({"nthread": 2, "seed": 41114, "disable_default_eval_metric": 1},
                          train, num_boost_round=100, obj=ExpectileLoss(tau),
                          custom_metric=ExpectileMetric(tau, XGBoost=True), maximize=False,
                          evals=[(valid, "valid")], evals_result=history, verbose_eval=False)
        prediction = model.predict(valid)
    scores = history["valid"][f"Expectile_tau{tau}"]
    assert scores[-1] < scores[0] * 0.2
    assert scores[-1] == pytest.approx(_reference_loss(prediction, y_valid, tau).mean(), rel=1e-5)
