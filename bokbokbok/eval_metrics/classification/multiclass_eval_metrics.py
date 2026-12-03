from sklearn.metrics import cohen_kappa_score
import numpy as np
from typing import Callable, TYPE_CHECKING, Union

if TYPE_CHECKING:
    import xgboost as xgb

def QuadraticWeightedKappaMetric(XGBoost: bool = False) -> Callable:
    """
    Calculates the [Quadratic Weighted Kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)
    between the labels and the predicted classes, where the predicted class is the class
    with the highest score.

    Args:
        XGBoost (Bool): Set to True if using XGBoost. We assume LightGBM as default use.
                        Note that you should also set `maximize=True` in the XGBoost train function

    """


    def quadratic_weighted_kappa_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix", 
        XGBoost: bool = XGBoost) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """
        Quadratic Weighted Kappa Metric.

        Args:
            yhat: Predictions
            dtrain: The XGBoost / LightGBM dataset
            XGBoost (Bool): If XGBoost is to be implemented

        Returns:
            Name of the eval metric, Eval score, Bool to maximise function

        """
        y = dtrain.get_label()
        yhat = np.asarray(yhat)

        if yhat.ndim == 2:
            # LightGBM >= 4 and XGBoost multi:softprob: shape (n_samples, n_classes)
            yhat = yhat.argmax(axis=1)
        elif yhat.size == len(y):
            # Already class predictions, e.g. XGBoost multi:softmax
            yhat = np.rint(yhat)
        else:
            # Flattened scores: XGBoost is row-major, older LightGBM is class-major
            num_class = yhat.size // len(y)
            if XGBoost:
                yhat = yhat.reshape(len(y), num_class)
            else:
                yhat = yhat.reshape(num_class, len(y)).T
            yhat = yhat.argmax(axis=1)

        qwk = cohen_kappa_score(y, yhat, weights="quadratic")

        if XGBoost:
            return "QWK", qwk
        else:
            return "QWK", qwk, True

    return quadratic_weighted_kappa_metric
