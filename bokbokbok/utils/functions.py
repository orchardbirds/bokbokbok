import numpy as np
from scipy.special import expit

from typing import Any

# Typing needs to be made more specific for different matrices, but w/e
def clip_sigmoid(yhat: Any) -> np.ndarray:
    """
    Applies the sigmoid function and ensures that the values lie in the range
    1e-15 <= yhat <= 1 - 1e-15.
    We clip to avoid dividing by zero in the loss functions.

    Args:
        yhat: The margin probabilities yet to be put into a sigmoid function

    Returns:
        yhat: The clipped probabilities
    """
    # float64 is required: in float32 (XGBoost's margin dtype) 1 - 1e-15 rounds to 1.0,
    # so the upper clip would not prevent log(1 - yhat) = -inf.
    yhat = expit(np.asarray(yhat, dtype=np.float64))
    return np.clip(yhat, 1e-15, 1 - 1e-15)


def _class_weights(alpha: Any, num_class: int) -> np.ndarray:
    """
    Broadcasts a scalar or per-class alpha to one weight per class.

    Args:
        alpha: A single scale, or one scale per class
        num_class: The number of classes

    Returns:
        weights: Array of shape (num_class,)
    """
    weights = np.asarray(alpha, dtype=np.float64)
    if weights.ndim == 0:
        return np.full(num_class, float(weights))
    if weights.shape != (num_class,):
        raise ValueError(f"alpha must be a scalar or have one value per class ({num_class}), got shape {weights.shape}.")
    return weights


def _multiclass_inputs(yhat: Any, dtrain: Any, name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Validates multiclass margins and returns them with the integer class labels.

    Args:
        yhat: Margin predictions of shape (n_samples, n_classes)
        dtrain: The XGBoost / LightGBM dataset
        name: Name of the calling loss or metric, used in the error message

    Returns:
        yhat: Margins as a float64 array of shape (n_samples, n_classes)
        y: Class labels as integers
    """
    yhat = np.asarray(yhat, dtype=np.float64)
    if yhat.ndim != 2:
        raise ValueError(
            f"{name} expects predictions of shape (n_samples, n_classes); "
            "use LightGBM >= 4 or XGBoost >= 2."
        )
    return yhat, dtrain.get_label().astype(int)


def _squared_log_inputs(yhat: Any, dtrain: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate single-target squared-log inputs and guard the prediction domain.

    Labels must be finite and nonnegative. Predictions must be finite and are
    floored at -1 + 1e-6 in a new float64 array, without changing caller data.
    """
    prediction = np.asarray(yhat, dtype=np.float64)
    y = np.asarray(dtrain.get_label(), dtype=np.float64)
    if prediction.ndim != 1 or y.shape != prediction.shape or y.size == 0:
        raise ValueError("Squared log error requires matching, nonempty 1-D predictions and labels.")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("Squared log error requires finite, nonnegative labels.")
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Squared log error requires finite predictions.")
    return np.maximum(prediction, -1 + 1e-6), y


def _regression_residual(yhat: Any, dtrain: Any, name: str) -> np.ndarray:
    """Return finite float64 residuals for matching, nonempty 1-D inputs."""
    prediction = np.asarray(yhat, dtype=np.float64)
    y = np.asarray(dtrain.get_label(), dtype=np.float64)
    if prediction.ndim != 1 or y.shape != prediction.shape or y.size == 0:
        raise ValueError(f"{name} requires matching, nonempty 1-D predictions and labels.")
    if not (np.all(np.isfinite(prediction)) and np.all(np.isfinite(y))):
        raise ValueError(f"{name} requires finite predictions and labels.")
    with np.errstate(over="ignore", invalid="ignore"):
        residual = prediction - y
    if not np.all(np.isfinite(residual)):
        raise ValueError(f"{name} residuals overflow float64; scale predictions and labels.")
    return residual
