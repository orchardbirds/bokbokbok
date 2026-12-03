import numpy as np
from scipy.special import log_softmax
from bokbokbok.utils import clip_sigmoid
from bokbokbok.utils.functions import _class_weights, _multiclass_inputs

from typing import Callable, Sequence, TYPE_CHECKING, Union

if TYPE_CHECKING:
    import xgboost as xgb

def WeightedCrossEntropyLoss(alpha: float = 0.5) -> Callable:
    """
    Calculates the Weighted Cross-Entropy Loss, which applies a factor alpha, allowing one to
    trade off recall and precision by up- or down-weighting the cost of a positive error relative
    to a negative error.

    A value alpha > 1 decreases the false negative count, hence increasing the recall.
    Conversely, setting alpha < 1 decreases the false positive count and increases the precision. 
    """

    def _gradient(
        yhat: np.ndarray, 
        dtrain: "xgb.DMatrix", 
        alpha: float) -> np.ndarray:
        """Compute the weighted cross-entropy gradient.

        Args:
            yhat (np.array): Margin predictions
            dtrain: The XGBoost / LightGBM dataset
            alpha (float): Scale applied

        Returns:
            grad: Weighted cross-entropy gradient
        """
        y = dtrain.get_label()

        yhat = clip_sigmoid(yhat)

        grad = (y * yhat * (alpha - 1)) + yhat - (alpha * y)

        return grad

    def _hessian(yhat: np.ndarray, dtrain: "xgb.DMatrix", alpha: float) -> np.ndarray:
        """Compute the weighted cross-entropy hessian.

        Args:
            yhat (np.array): Margin predictions
            dtrain: The XGBoost / LightGBM dataset
            alpha (float): Scale applied

        Returns:
            hess: Weighted cross-entropy Hessian
        """
        y = dtrain.get_label()
        yhat = clip_sigmoid(yhat)

        hess = (y * (alpha - 1) + 1) * yhat * (1 - yhat)

        return hess

    def weighted_cross_entropy(
            yhat: np.ndarray,
            dtrain: "xgb.DMatrix",
            alpha: float = alpha
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate gradient and hessian for weight cross-entropy,

        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset
            alpha (float): Scale applied

        Returns:
            grad: Weighted cross-entropy gradient
            hess: Weighted cross-entropy Hessian
        """
        grad = _gradient(yhat, dtrain, alpha=alpha)

        hess = _hessian(yhat, dtrain, alpha=alpha)

        return grad, hess

    return weighted_cross_entropy


def WeightedFocalLoss(alpha: float = 1.0, gamma: float = 2.0) -> Callable:
    """
    Calculates the [Weighted Focal Loss.](https://arxiv.org/pdf/1708.02002.pdf)

    Note that if using alpha = 1 and gamma = 0,
    this is the same as using regular Cross Entropy.

    The more gamma is increased, the more the model is focussed on the hard, misclassified examples.

    A value alpha > 1 decreases the false negative count, hence increasing the recall.
    Conversely, setting alpha < 1 decreases the false positive count and increases the precision. 

    """

    def _gradient(yhat: np.ndarray, dtrain: "xgb.DMatrix", alpha: float, gamma: float) -> np.ndarray:
        """Compute the weighted focal gradient.

        Args:
            yhat (np.array): Margin predictions
            dtrain: The XGBoost / LightGBM dataset
            alpha (float): Scale applied
            gamma (float): Focusing parameter

        Returns:
            grad: Weighted Focal Loss gradient
        """
        y = dtrain.get_label()

        yhat = clip_sigmoid(yhat)

        grad = (
                alpha * y * np.power(1 - yhat, gamma) * (gamma * yhat * np.log(yhat) + yhat - 1) +
                (1 - y) * np.power(yhat, gamma) * (yhat - gamma * np.log(1 - yhat) * (1 - yhat))
                )

        return grad

    def _hessian(yhat: np.ndarray, dtrain: "xgb.DMatrix", alpha: float, gamma: float) -> np.ndarray:
        """Compute the weighted focal hessian.

        Args:
            yhat (np.array): Margin predictions
            dtrain: The XGBoost / LightGBM dataset
            alpha (float): Scale applied
            gamma (float): Focusing parameter

        Returns:
            hess: Weighted Focal Loss Hessian
        """
        y = dtrain.get_label()

        yhat = clip_sigmoid(yhat)

        hess = (
                alpha * y * yhat * np.power(1 - yhat, gamma) * (
                    gamma * (1 - yhat) * np.log(yhat) + 2 * gamma * (1 - yhat) -
                    np.power(gamma, 2) * yhat * np.log(yhat) + 1 - yhat) +
                (1 - y) * np.power(yhat, gamma) * (1 - yhat) * (
                    yhat * (2 * gamma + gamma * np.log(1 - yhat) + 1) -
                    np.power(gamma, 2) * (1 - yhat) * np.log(1 - yhat))
                )

        return hess

    def focal_loss(
            yhat: np.ndarray,
            dtrain: "xgb.DMatrix",
            alpha: float = alpha,
            gamma: float = gamma) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate gradient and hessian for Focal Loss,

        Args:
            yhat (np.array): Margin predictions
            dtrain: The XGBoost / LightGBM dataset
            alpha (float): Scale applied
            gamma (float): Focusing parameter

        Returns:
            grad: Focal Loss gradient
            hess: Focal Loss Hessian
        """

        grad = _gradient(yhat, dtrain, alpha=alpha, gamma=gamma)

        hess = _hessian(yhat, dtrain, alpha=alpha, gamma=gamma)

        return grad, hess

    return focal_loss


def MulticlassFocalLoss(
    alpha: Union[float, Sequence[float]] = 1.0,
    gamma: float = 2.0,
) -> Callable:
    """
    Calculates the multiclass (softmax) [Focal Loss.](https://arxiv.org/pdf/1708.02002.pdf)

    For a sample with true class c and softmax probability p_c, the loss is
    -alpha_c * (1 - p_c)^gamma * log(p_c).

    Note that if using alpha = 1 and gamma = 0, this is the same as using regular softmax Cross Entropy.

    The more gamma is increased, the more the model is focussed on the hard, misclassified examples.
    Use a per-class alpha to up-weight rare classes.

    Requires LightGBM >= 4 or XGBoost >= 2, which pass multiclass predictions as an array of
    shape (n_samples, n_classes). Labels must be the class indices 0, ..., n_classes - 1.

    For gamma > 0 the loss is not convex, so some Hessian values can be negative. They are returned
    exactly, as in WeightedFocalLoss.

    Args:
        alpha (float or sequence of floats): Scale applied to every class, or one scale per class.
        gamma (float): Focusing parameter.
    """

    def _components(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
        alpha: Union[float, Sequence[float]],
        gamma: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the multiclass focal gradient and diagonal Hessian.

        Args:
            yhat (np.array): Margin predictions of shape (n_samples, n_classes)
            dtrain: The XGBoost / LightGBM dataset
            alpha (float or sequence of floats): Scale applied
            gamma (float): Focusing parameter

        Returns:
            grad: Multiclass Focal Loss gradient
            hess: Multiclass Focal Loss diagonal Hessian
        """
        yhat, y = _multiclass_inputs(yhat, dtrain, "MulticlassFocalLoss")
        n, num_class = yhat.shape
        rows = np.arange(n)
        is_target = np.zeros((n, num_class), dtype=bool)
        is_target[rows, y] = True
        alpha_c = _class_weights(alpha, num_class)[y]

        log_p = log_softmax(yhat, axis=1)
        p = np.exp(log_p)
        log_pc = log_p[rows, y]
        pc = np.exp(log_pc)
        # 1 - p_c summed from the other classes avoids cancellation when p_c is close to 1
        q = np.maximum(np.where(is_target, 0.0, p).sum(axis=1), np.finfo(np.float64).tiny)

        # Written in terms of r_j = p_j / q <= 1 so no (1 - p_c)^(gamma - k) term can blow up
        r = p / q[:, None]
        s = np.where(is_target, 1.0, -r)
        a = gamma * pc * log_pc - q
        b = -gamma * (gamma - 1) * pc ** 2 * log_pc + 2 * gamma * q * pc + q ** 2
        t = np.where(is_target, (q - pc)[:, None], r * (2 * p - 1))
        scale = alpha_c * np.power(q, gamma)

        grad = (scale * a)[:, None] * s
        hess = scale[:, None] * (s ** 2 * b[:, None] + a[:, None] * t)

        return grad, hess

    def multiclass_focal_loss(
            yhat: np.ndarray,
            dtrain: "xgb.DMatrix",
            alpha: Union[float, Sequence[float]] = alpha,
            gamma: float = gamma) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate gradient and hessian for Multiclass Focal Loss,

        Args:
            yhat (np.array): Margin predictions of shape (n_samples, n_classes)
            dtrain: The XGBoost / LightGBM dataset
            alpha (float or sequence of floats): Scale applied
            gamma (float): Focusing parameter

        Returns:
            grad: Multiclass Focal Loss gradient, shape (n_samples, n_classes)
            hess: Multiclass Focal Loss diagonal Hessian, shape (n_samples, n_classes)
        """
        return _components(yhat, dtrain, alpha=alpha, gamma=gamma)

    return multiclass_focal_loss


def MulticlassWeightedCrossEntropyLoss(alpha: Union[float, Sequence[float]] = 1.0) -> Callable:
    """
    Calculates the multiclass (softmax) Weighted Cross-Entropy Loss, which applies a factor
    alpha_c to the cost of an error on each true class c.

    For a sample with true class c and softmax probability p_c, the loss is -alpha_c * log(p_c).

    Use a per-class alpha to up-weight rare classes: a larger alpha_c puts more emphasis on class c.
    With alpha = 1 this is regular softmax Cross Entropy. This is the same loss as MulticlassFocalLoss
    with gamma = 0. For nonnegative alpha it is convex, so its Hessian is never negative.

    Requires LightGBM >= 4 or XGBoost >= 2, which pass multiclass predictions as an array of
    shape (n_samples, n_classes). Labels must be the class indices 0, ..., n_classes - 1.

    Args:
        alpha (float or sequence of floats): Scale applied to every class, or one scale per class.
    """

    def _components(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
        alpha: Union[float, Sequence[float]],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute the multiclass weighted cross-entropy gradient and diagonal Hessian.

        Args:
            yhat (np.array): Margin predictions of shape (n_samples, n_classes)
            dtrain: The XGBoost / LightGBM dataset
            alpha (float or sequence of floats): Scale applied

        Returns:
            grad: Multiclass Weighted Cross-Entropy gradient
            hess: Multiclass Weighted Cross-Entropy diagonal Hessian
        """
        yhat, y = _multiclass_inputs(yhat, dtrain, "MulticlassWeightedCrossEntropyLoss")
        n, num_class = yhat.shape
        alpha_c = _class_weights(alpha, num_class)[y][:, None]

        p = np.exp(log_softmax(yhat, axis=1))
        onehot = np.zeros((n, num_class))
        onehot[np.arange(n), y] = 1.0

        grad = alpha_c * (p - onehot)
        hess = alpha_c * p * (1 - p)

        return grad, hess

    def multiclass_weighted_cross_entropy(
            yhat: np.ndarray,
            dtrain: "xgb.DMatrix",
            alpha: Union[float, Sequence[float]] = alpha
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate gradient and hessian for Multiclass Weighted Cross-Entropy,

        Args:
            yhat (np.array): Margin predictions of shape (n_samples, n_classes)
            dtrain: The XGBoost / LightGBM dataset
            alpha (float or sequence of floats): Scale applied

        Returns:
            grad: Multiclass Weighted Cross-Entropy gradient, shape (n_samples, n_classes)
            hess: Multiclass Weighted Cross-Entropy diagonal Hessian, shape (n_samples, n_classes)
        """
        return _components(yhat, dtrain, alpha=alpha)

    return multiclass_weighted_cross_entropy
