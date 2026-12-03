from sklearn.metrics import cohen_kappa_score
import numpy as np
from scipy.special import log_softmax
from bokbokbok.utils.functions import _class_weights
from typing import Callable, Sequence, TYPE_CHECKING, Union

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


def MulticlassFocalMetric(
    alpha: Union[float, Sequence[float]] = 1.0,
    gamma: float = 2.0,
    XGBoost: bool = False,
    ) -> Callable:
    """
    Implements the multiclass (softmax) [Focal Loss](https://arxiv.org/pdf/1708.02002.pdf) as an
    evaluation metric, to be used together with MulticlassFocalLoss.

    Predictions are expected to be raw margins of shape (n_samples, n_classes), as passed when training
    with a custom objective in LightGBM >= 4 or XGBoost >= 2.

    Args:
        alpha (float or sequence of floats): Scale applied to every class, or one scale per class.
        gamma (float): The focusing parameter to be applied
        XGBoost (Bool): Set to True if using XGBoost. We assume LightGBM as default use.
                        Note that you should also set `maximize=False` in the XGBoost train function
    """

    def multiclass_focal_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
        alpha: Union[float, Sequence[float]] = alpha,
        gamma: float = gamma,
        XGBoost: bool = XGBoost) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """
        Multiclass Focal Loss Metric.

        Args:
            yhat: Margin predictions of shape (n_samples, n_classes)
            dtrain: The XGBoost / LightGBM dataset
            alpha (float or sequence of floats): Scale applied
            gamma (float): Focusing parameter
            XGBoost (Bool): If XGBoost is to be implemented

        Returns:
            Name of the eval metric, Eval score, Bool to minimise function

        """
        yhat = np.asarray(yhat, dtype=np.float64)
        if yhat.ndim != 2:
            raise ValueError(
                "MulticlassFocalMetric expects predictions of shape (n_samples, n_classes); "
                "use LightGBM >= 4 or XGBoost >= 2."
            )
        y = dtrain.get_label().astype(int)
        rows = np.arange(len(y))
        log_pc = log_softmax(yhat, axis=1)[rows, y]
        alpha_c = _class_weights(alpha, yhat.shape[1])[y]

        elements = -alpha_c * np.power(-np.expm1(log_pc), gamma) * log_pc
        score = float(np.mean(elements))

        name = f"MulticlassFocal_gamma{gamma}"
        if XGBoost:
            return name, score
        else:
            return name, score, False

    return multiclass_focal_metric
