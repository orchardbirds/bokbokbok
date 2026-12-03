import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from scipy.special import softmax
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split
from bokbokbok.loss_functions.classification import MulticlassFocalLoss
from bokbokbok.eval_metrics.classification import MulticlassFocalMetric


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y, dtype=float)

    def get_label(self):
        return self.y


def _reference_loss(z, y, alpha, gamma):
    """Per-sample multiclass focal loss computed directly from its definition."""
    p = softmax(z, axis=1)
    pc = p[np.arange(len(y)), y]
    alpha_c = np.broadcast_to(np.asarray(alpha, dtype=float), (z.shape[1],))[y]
    return -alpha_c * (1 - pc) ** gamma * np.log(pc)


def _random_problem(seed=0, n=200, k=4):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 3, (n, k)), rng.integers(0, k, n)


@pytest.mark.parametrize("alpha,gamma", [(1.0, 0.0), (1.0, 0.5), (0.25, 1.0), ([0.5, 1.0, 2.0, 3.0], 2.0), (1.0, 5.0)])
def test_multiclass_focal_derivatives_match_finite_differences(alpha, gamma):
    z, y = _random_problem()
    h = 1e-5
    objective = MulticlassFocalLoss(alpha=alpha, gamma=gamma)
    grad, hess = objective(z, _Labels(y))

    num_grad = np.zeros_like(z)
    num_hess = np.zeros_like(z)
    for j in range(z.shape[1]):
        step = np.zeros(z.shape[1])
        step[j] = h
        num_grad[:, j] = (_reference_loss(z + step, y, alpha, gamma) - _reference_loss(z - step, y, alpha, gamma)) / (2 * h)
        num_hess[:, j] = (objective(z + step, _Labels(y))[0][:, j] - objective(z - step, _Labels(y))[0][:, j]) / (2 * h)

    assert grad.shape == hess.shape == z.shape
    assert np.allclose(grad, num_grad, rtol=1e-5, atol=1e-7)
    assert np.allclose(hess, num_hess, rtol=1e-5, atol=1e-7)


def test_multiclass_focal_reduces_to_softmax_cross_entropy():
    z, y = _random_problem(seed=1)
    p = softmax(z, axis=1)
    onehot = np.eye(z.shape[1])[y]
    grad, hess = MulticlassFocalLoss(alpha=1.0, gamma=0.0)(z, _Labels(y))
    assert np.allclose(grad, p - onehot)
    assert np.allclose(hess, p * (1 - p))

    _, score, higher_is_better = MulticlassFocalMetric(alpha=1.0, gamma=0.0)(z, _Labels(y))
    assert np.isclose(score, log_loss(y, p, labels=range(z.shape[1])))
    assert higher_is_better is False


@pytest.mark.parametrize("gamma", [0.0, 2.0])
def test_multiclass_focal_finite_on_extreme_float32_margins(gamma):
    z = np.array([[1000, -1000, 0, 5], [-800, 800, 0, 0], [0, 0, 0, 0], [40, 40, -40, -40]], dtype=np.float32)
    labels = _Labels([0, 0, 2, 3])
    grad, hess = MulticlassFocalLoss(gamma=gamma)(z, labels)
    _, score = MulticlassFocalMetric(gamma=gamma, XGBoost=True)(z, labels)
    assert np.all(np.isfinite(grad)) and np.all(np.isfinite(hess)) and np.isfinite(score)


def test_multiclass_focal_metric_matches_definition():
    z, y = _random_problem(seed=2)
    alpha = [0.5, 1.0, 2.0, 3.0]
    _, score, _ = MulticlassFocalMetric(alpha=alpha, gamma=2.0)(z, _Labels(y))
    assert np.isclose(score, _reference_loss(z, y, alpha, 2.0).mean())


def test_multiclass_focal_rejects_bad_inputs():
    z, y = _random_problem()
    with pytest.raises(ValueError):
        MulticlassFocalLoss()(z.T.ravel(), _Labels(y))
    with pytest.raises(ValueError):
        MulticlassFocalMetric()(z.ravel(), _Labels(y))
    with pytest.raises(ValueError):
        MulticlassFocalLoss(alpha=[1.0, 2.0])(z, _Labels(y))


def _imbalanced_multiclass():
    X, y = make_classification(n_samples=2000, n_features=20, n_informative=8, n_classes=4,
                               weights=[0.7, 0.15, 0.1, 0.05], random_state=41114)
    return train_test_split(X, y, test_size=0.3, random_state=41114, stratify=y)


def test_multiclass_focal_lightgbm_end_to_end():
    X_train, X_valid, y_train, y_valid = _imbalanced_multiclass()
    train = lgb.Dataset(X_train, y_train)
    valid = lgb.Dataset(X_valid, y_valid, reference=train)
    history = {}
    clf = lgb.train(params={"objective": MulticlassFocalLoss(alpha=[1.0, 2.0, 2.0, 4.0], gamma=2.0),
                            "num_class": 4, "n_estimators": 100, "learning_rate": 0.1,
                            "seed": 41114, "verbose": -1},
                    train_set=train,
                    valid_sets=[valid],
                    valid_names=["valid"],
                    feval=MulticlassFocalMetric(alpha=[1.0, 2.0, 2.0, 4.0], gamma=2.0),
                    callbacks=[lgb.record_evaluation(history)])
    margins = clf.predict(X_valid)
    scores = history["valid"]["MulticlassFocal_gamma2.0"]
    assert margins.shape == (len(y_valid), 4)
    assert scores[-1] < scores[0]
    assert accuracy_score(y_valid, margins.argmax(axis=1)) > 0.8


def test_multiclass_focal_xgboost_end_to_end():
    X_train, X_valid, y_train, y_valid = _imbalanced_multiclass()
    dtrain = xgb.DMatrix(X_train, y_train)
    dvalid = xgb.DMatrix(X_valid, y_valid)
    history = {}
    bst = xgb.train({"num_class": 4, "learning_rate": 0.1, "seed": 41114, "disable_default_eval_metric": 1},
                    dtrain=dtrain,
                    num_boost_round=100,
                    obj=MulticlassFocalLoss(gamma=2.0),
                    custom_metric=MulticlassFocalMetric(gamma=2.0, XGBoost=True),
                    maximize=False,
                    evals=[(dvalid, "valid")],
                    evals_result=history,
                    verbose_eval=False)
    margins = bst.predict(dvalid, output_margin=True)
    scores = history["valid"]["MulticlassFocal_gamma2.0"]
    assert margins.shape == (len(y_valid), 4)
    assert scores[-1] < scores[0]
    assert accuracy_score(y_valid, margins.argmax(axis=1)) > 0.8
