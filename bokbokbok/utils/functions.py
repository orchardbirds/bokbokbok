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
