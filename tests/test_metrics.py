import numpy as np
import pytest
import lightgbm as lgb
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import cohen_kappa_score, f1_score
from bokbokbok.eval_metrics.classification import F1_Score_Binary, QuadraticWeightedKappaMetric
from bokbokbok.eval_metrics.regression import LogCoshMetric, RMSPEMetric
from bokbokbok.loss_functions.regression import SPELoss


class _Labels:
    def __init__(self, y):
        self.y = np.asarray(y, dtype=float)

    def get_label(self):
        return self.y


def _multiclass_data():
    return make_classification(n_samples=600, n_features=10, n_informative=6,
                               n_classes=3, random_state=41114)


def test_qwk_lightgbm_matches_predictions():
    X, y = _multiclass_data()
    train = lgb.Dataset(X, y)
    history = {}
    clf = lgb.train(params={"objective": "multiclass", "num_class": 3, "n_estimators": 20,
                            "seed": 41114, "verbose": -1, "metric": "None"},
                    train_set=train,
                    valid_sets=[train],
                    valid_names=["train"],
                    feval=QuadraticWeightedKappaMetric(),
                    callbacks=[lgb.record_evaluation(history)])
    expected = cohen_kappa_score(y, clf.predict(X).argmax(axis=1), weights="quadratic")
    assert np.isclose(history["train"]["QWK"][-1], expected)


@pytest.mark.parametrize("objective", ["multi:softprob", "multi:softmax"])
def test_qwk_xgboost_matches_predictions(objective):
    X, y = _multiclass_data()
    dtrain = xgb.DMatrix(X, y)
    history = {}
    bst = xgb.train({"objective": objective, "num_class": 3, "seed": 41114,
                     "disable_default_eval_metric": 1},
                    dtrain=dtrain,
                    num_boost_round=20,
                    custom_metric=QuadraticWeightedKappaMetric(XGBoost=True),
                    maximize=True,
                    evals=[(dtrain, "train")],
                    evals_result=history,
                    verbose_eval=False)
    preds = bst.predict(dtrain)
    classes = preds.argmax(axis=1) if preds.ndim == 2 else preds
    expected = cohen_kappa_score(y, classes, weights="quadratic")
    assert np.isclose(history["train"]["QWK"][-1], expected, atol=1e-6)


def test_qwk_class_count_comes_from_predictions_not_labels():
    # Validation labels only contain classes 0 and 1, but the model scores 3 classes.
    y = np.array([0, 1, 0, 1])
    scores = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.7, 0.2, 0.1], [0.2, 0.3, 0.5]])
    expected = cohen_kappa_score(y, scores.argmax(axis=1), weights="quadratic")
    for preds, xgb_flag in [(scores, False), (scores.ravel(order="F"), False), (scores.ravel(), True)]:
        name, value, *_ = QuadraticWeightedKappaMetric(XGBoost=xgb_flag)(preds, _Labels(y))
        assert name == "QWK" and np.isclose(value, expected)


def test_f1_probabilities_and_margins():
    y = np.array([0, 1, 1, 0, 1])
    probs = np.array([0.2, 0.7, 0.4, 0.6, 0.9])
    margins = np.log(probs / (1 - probs))
    expected = f1_score(y, (probs > 0.5).astype(int))
    assert np.isclose(F1_Score_Binary()(probs, _Labels(y))[1], expected)
    assert np.isclose(F1_Score_Binary(margin=True)(margins, _Labels(y))[1], expected)
    assert np.isclose(F1_Score_Binary(average="micro", margin=True, XGBoost=True)(margins, _Labels(y))[1],
                      f1_score(y, (probs > 0.5).astype(int), average="micro"))


def test_log_cosh_metric_large_residuals():
    yhat = np.array([0.0, 0.5, 1000.0])
    y = np.array([0.0, 0.0, 0.0])
    _, value, _ = LogCoshMetric()(yhat, _Labels(y))
    expected = (0.0 + np.log(np.cosh(0.5)) + (1000.0 - np.log(2))) / 3
    assert np.isfinite(value) and np.isclose(value, expected)


def test_percentage_error_rejects_zero_labels():
    labels = _Labels([1.0, 0.0, 2.0])
    yhat = np.array([1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        RMSPEMetric()(yhat, labels)
    with pytest.raises(ValueError):
        SPELoss()(yhat, labels)
    _, value, _ = RMSPEMetric()(np.array([1.0, 3.0]), _Labels([2.0, 2.0]))
    assert np.isclose(value, 0.5)
