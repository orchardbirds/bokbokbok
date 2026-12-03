import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.special import softmax
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.classification import MulticlassFocalLoss, MulticlassWeightedCrossEntropyLoss
from bokbokbok.eval_metrics.classification import MulticlassFocalMetric, MulticlassWeightedCrossEntropyMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y, dtype=float)

    def get_label(self):
        return self.y


def _random_problem():
    rng = np.random.default_rng(41114)
    return rng.normal(0, 3, (200, 4)), rng.integers(0, 4, 200)


def _reference_loss(z, y, alpha):
    p = softmax(z, axis=1)
    weights = np.broadcast_to(np.asarray(alpha), (z.shape[1],))[y]
    return -weights * np.log(p[np.arange(len(y)), y])


@pytest.mark.parametrize("alpha", [1.0, 0.25, [0.5, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]])
def test_multiclass_wce_derivatives_match_finite_differences(alpha):
    z, y = _random_problem()
    objective = MulticlassWeightedCrossEntropyLoss(alpha=alpha)
    grad, hess = objective(z, _Labels(y))
    step_size = 1e-5
    for j in range(z.shape[1]):
        step = np.zeros(z.shape[1])
        step[j] = step_size
        num_grad = (_reference_loss(z + step, y, alpha) - _reference_loss(z - step, y, alpha)) / (2 * step_size)
        num_hess = (objective(z + step, _Labels(y))[0][:, j] - objective(z - step, _Labels(y))[0][:, j]) / (2 * step_size)
        np.testing.assert_allclose(grad[:, j], num_grad, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(hess[:, j], num_hess, rtol=1e-5, atol=1e-7)
    assert grad.shape == hess.shape == z.shape
    assert np.all(hess >= 0)


def test_multiclass_wce_reduces_to_softmax_cross_entropy():
    z, y = _random_problem()
    p = softmax(z, axis=1)
    grad, hess = MulticlassWeightedCrossEntropyLoss()(z, _Labels(y))
    np.testing.assert_allclose(grad, p - np.eye(z.shape[1])[y], atol=1e-15)
    np.testing.assert_allclose(hess, p * (1 - p), atol=1e-15)
    name, score, higher_is_better = MulticlassWeightedCrossEntropyMetric()(z, _Labels(y))
    assert name == "MulticlassWCE"
    assert higher_is_better is False
    assert score == pytest.approx(log_loss(y, p, labels=range(z.shape[1])))


@pytest.mark.parametrize("alpha", [0.25, [0.5, 1.0, 2.0, 3.0]])
def test_multiclass_wce_matches_focal_with_gamma_zero(alpha):
    z, y = _random_problem()
    actual = MulticlassWeightedCrossEntropyLoss(alpha=alpha)(z, _Labels(y))
    expected = MulticlassFocalLoss(alpha=alpha, gamma=0.0)(z, _Labels(y))
    for a, e in zip(actual, expected):
        np.testing.assert_allclose(a, e, atol=1e-14)
    _, score = MulticlassWeightedCrossEntropyMetric(alpha=alpha, XGBoost=True)(z, _Labels(y))
    _, focal_score = MulticlassFocalMetric(alpha=alpha, gamma=0.0, XGBoost=True)(z, _Labels(y))
    assert score == pytest.approx(focal_score)


@pytest.mark.parametrize("xgboost", [False, True])
def test_multiclass_wce_metric_matches_definition(xgboost):
    z, y = _random_problem()
    alpha = [0.5, 1.0, 2.0, 3.0]
    result = MulticlassWeightedCrossEntropyMetric(alpha=alpha, XGBoost=xgboost)(z, _Labels(y))
    assert len(result) == (2 if xgboost else 3)
    assert result[1] == pytest.approx(_reference_loss(z, y, alpha).mean())


def test_multiclass_wce_extreme_float32_margins():
    z = np.array([[1000, -1000, 0, 5], [-800, 800, 0, 0], [0, 0, 0, 0], [40, 40, -40, -40]], dtype=np.float32)
    labels = _Labels([0, 0, 2, 3])
    grad, hess = MulticlassWeightedCrossEntropyLoss()(z, labels)
    _, score = MulticlassWeightedCrossEntropyMetric(XGBoost=True)(z, labels)
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(hess)) and np.isfinite(score)
    # Independent log-sum-exp values, including confidently incorrect examples.
    expected = (0 + 1600 + np.log(4) + 80 + np.log(2)) / 4
    assert score == pytest.approx(expected)


@pytest.mark.parametrize("factory", [MulticlassWeightedCrossEntropyLoss, MulticlassWeightedCrossEntropyMetric])
def test_multiclass_wce_rejects_bad_inputs(factory):
    z, y = _random_problem()
    with pytest.raises(ValueError, match="shape"):
        factory()(z.ravel(), _Labels(y))
    with pytest.raises(ValueError, match="one value per class"):
        factory(alpha=[1.0, 2.0])(z, _Labels(y))


def _imbalanced_multiclass():
    X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, n_classes=4,
                               weights=[0.7, 0.15, 0.1, 0.05], random_state=41114)
    return train_test_split(X, y, test_size=0.3, random_state=41114, stratify=y)


def test_multiclass_wce_lightgbm_end_to_end():
    X_train, X_valid, y_train, y_valid = _imbalanced_multiclass()
    train = lgb.Dataset(X_train, y_train)
    valid = lgb.Dataset(X_valid, y_valid, reference=train)
    alpha = [1.0, 2.0, 2.0, 4.0]
    history = {}
    clf = lgb.train(params={"objective": MulticlassWeightedCrossEntropyLoss(alpha=alpha),
                            "num_class": 4, "learning_rate": 0.1, "num_threads": 4,
                            "seed": 41114, "verbose": -1},
                    num_boost_round=100,
                    train_set=train,
                    valid_sets=[valid],
                    valid_names=["valid"],
                    feval=MulticlassWeightedCrossEntropyMetric(alpha=alpha),
                    callbacks=[lgb.record_evaluation(history)])
    margins = clf.predict(X_valid)
    scores = history["valid"]["MulticlassWCE"]
    assert margins.shape == (len(y_valid), 4)
    assert scores[-1] < scores[0]
    assert accuracy_score(y_valid, margins.argmax(axis=1)) > 0.8


def test_multiclass_wce_xgboost_end_to_end():
    X_train, X_valid, y_train, y_valid = _imbalanced_multiclass()
    dtrain = xgb.DMatrix(X_train, y_train)
    dvalid = xgb.DMatrix(X_valid, y_valid)
    alpha = [1.0, 2.0, 2.0, 4.0]
    history = {}
    bst = xgb.train({"num_class": 4, "learning_rate": 0.1, "seed": 41114,
                     "nthread": 4, "disable_default_eval_metric": 1},
                    dtrain=dtrain,
                    num_boost_round=100,
                    obj=MulticlassWeightedCrossEntropyLoss(alpha=alpha),
                    custom_metric=MulticlassWeightedCrossEntropyMetric(alpha=alpha, XGBoost=True),
                    maximize=False,
                    evals=[(dvalid, "valid")],
                    evals_result=history,
                    verbose_eval=False)
    margins = bst.predict(dvalid, output_margin=True)
    scores = history["valid"]["MulticlassWCE"]
    assert margins.shape == (len(y_valid), 4)
    assert scores[-1] < scores[0]
    assert accuracy_score(y_valid, margins.argmax(axis=1)) > 0.8
