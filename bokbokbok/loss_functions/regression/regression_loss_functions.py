import numpy as np
from bokbokbok.utils.functions import _regression_residual, _squared_log_inputs

from typing import Callable, TYPE_CHECKING

if TYPE_CHECKING:
    import xgboost as xgb

def LogCoshLoss() -> Callable:
    """
    [Log Cosh Loss](https://openreview.net/pdf?id=rkglvsC9Ym) is an alternative to Mean Absolute Error.
    """

    def _gradient(yhat: np.ndarray, dtrain: "xgb.DMatrix") -> np.ndarray:
        """Compute the log cosh gradient.

        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset

        Returns:
            log cosh gradient
        """

        y = dtrain.get_label()
        return -np.tanh(y - yhat)

    def _hessian(yhat: np.ndarray, dtrain: "xgb.DMatrix") -> np.ndarray:
        """Compute the log cosh hessian.

        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset

        Returns:
            log cosh Hessian
        """

        y = dtrain.get_label()
        return 1. / np.power(np.cosh(y - yhat), 2)

    def log_cosh_loss(
            yhat: np.ndarray,
            dtrain: "xgb.DMatrix"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate gradient and hessian for log cosh loss.

        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset

        Returns:
            grad: log cosh loss gradient
            hess: log cosh loss Hessian
        """
        grad = _gradient(yhat, dtrain)

        hess = _hessian(yhat, dtrain)

        return grad, hess

    return log_cosh_loss


def SPELoss() -> Callable:
    """
    Squared Percentage Error loss
    """

    def _gradient(yhat: np.ndarray, dtrain: "xgb.DMatrix") -> np.ndarray:
        """
        Compute the gradient squared percentage error.
        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset

        Returns:
            SPE Gradient
        """
        y = dtrain.get_label()
        return -2*(y-yhat)/(y**2)

    def _hessian(dtrain: "xgb.DMatrix") -> np.ndarray:
        """
        Compute the hessian for squared percentage error.
        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset

        Returns:
            SPE Hessian
        """
        y = dtrain.get_label()
        return 2/(y**2)

    def squared_percentage(
        yhat: np.ndarray, 
        dtrain: "xgb.DMatrix"
        ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculate gradient and hessian for squared percentage error.

        Args:
            yhat (np.array): Predictions
            dtrain: The XGBoost / LightGBM dataset

        Returns:
            grad: SPE loss gradient
            hess: SPE loss Hessian
        """
        if np.any(dtrain.get_label() == 0):
            raise ValueError("Squared Percentage Error is undefined for zero labels.")

        grad = _gradient(yhat, dtrain)

        hess = _hessian(dtrain)

        return grad, hess

    return squared_percentage


def ExpectileLoss(tau: float = 0.5) -> Callable:
    """
    Asymmetric squared error for expectile regression.

    For residual r = y - prediction, the loss is tau * r**2 when r >= 0 and
    (1 - tau) * r**2 otherwise. Higher tau penalises underprediction more heavily.
    At tau = 0.5 this is half the squared error and targets the conditional mean,
    not the median. Expectiles are not quantiles and remain sensitive to outliers.

    Args:
        tau (float): Expectile level, strictly between 0 and 1.

    Dataset sample weights are not applied automatically.
    """
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between 0 and 1.")

    def expectile_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the gradient and Hessian with respect to predictions.

        At zero residual the gradient is zero. The second derivative does not
        exist there unless tau = 0.5; we use the underprediction-side curvature.
        """
        residual = np.asarray(yhat, dtype=np.float64) - np.asarray(dtrain.get_label(), dtype=np.float64)
        weight = np.where(residual <= 0, tau, 1 - tau)
        return 2 * weight * residual, 2 * weight

    return expectile_loss


def LINEXLoss(a: float = 1.0) -> Callable:
    """
    Linear-exponential asymmetric regression loss: exp(a * e) - a * e - 1,
    where e = prediction - target.

    Positive a penalises overprediction exponentially and underprediction linearly;
    negative a reverses the direction. Larger abs(a) increases the asymmetry at a
    fixed error scale. Near zero error the loss is approximately a**2 * e**2 / 2.

    Args:
        a (float): Finite, nonzero asymmetry parameter.

    Scale targets or reduce abs(a) to avoid exponential overflow. Nonfinite
    calculations raise ValueError, without clipping. Hessians can underflow to zero
    far into the linear tail. Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(a) or not np.isfinite(a) or a == 0:
        raise ValueError("a must be a finite, nonzero scalar.")
    a = np.float64(a)

    def linex_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact LINEX gradient and Hessian in float64."""
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.asarray(yhat, dtype=np.float64) - np.asarray(dtrain.get_label(), dtype=np.float64)
            scaled_error = a * error
            grad = a * np.expm1(scaled_error)
            hess = a * (a * np.exp(scaled_error))
        if not (np.all(np.isfinite(scaled_error)) and
                np.all(np.isfinite(grad)) and np.all(np.isfinite(hess))):
            raise ValueError("LINEX requires finite calculations; scale targets or reduce abs(a).")
        return grad, hess

    return linex_loss


def SLELoss() -> Callable:
    """
    Squared Log Error: half of (log1p(prediction) - log1p(target))**2.

    Use RMSLEMetric to monitor training. Labels must be finite and nonnegative,
    including zero. Predictions are on the original target scale, not log margins.
    Finite predictions below -1 + 1e-6 are floored there for log-domain safety,
    without mutating caller data. Derivatives are evaluated at the guarded value,
    not through the clipping operation.

    The exact Hessian can be negative for large overpredictions and is returned
    unchanged. Small learning rates and max_delta_step can help stabilise training.
    Dataset sample weights are not applied automatically.
    """
    def squared_log_error(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the squared-log-error gradient and exact Hessian in float64."""
        prediction, y = _squared_log_inputs(yhat, dtrain)
        difference = np.log1p(prediction) - np.log1p(y)
        inverse = 1 / (1 + prediction)
        grad = difference * inverse
        # Multiplying by the inverse twice avoids overflowing (1 + prediction)**2.
        hess = (1 - difference) * inverse * inverse
        return grad, hess

    return squared_log_error


def HuberLoss(delta: float = 1.0, hessian_floor: float = 1.0) -> Callable:
    """
    Huber regression loss: quadratic near zero error and linear in the tails.

    For e = prediction - target, the loss is e**2 / 2 when abs(e) <= delta
    and delta * (abs(e) - delta / 2) otherwise. Its gradient is clipped to
    [-delta, delta], reducing the influence of large target errors.

    Args:
        delta (float): Finite, positive transition threshold in target units.
        hessian_floor (float): Finite, nonnegative lower bound on curvature.
            The default 1.0 uses unit surrogate curvature, as LightGBM's built-in
            Huber objective does, so tail samples still contribute to tree fitting.
            Use 0.0 for the exact Hessian away from the transition points, but
            zero-curvature tails can stall training. This changes only the
            curvature supplied to the tree learner, not the loss or gradient.

    At abs(e) = delta the second derivative is undefined; we use the quadratic
    side's curvature of 1 before applying the floor. Single-target inputs and
    residuals must be finite. Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(delta) or not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite, positive scalar.")
    if not np.isscalar(hessian_floor) or not np.isfinite(hessian_floor) or hessian_floor < 0:
        raise ValueError("hessian_floor must be a finite, nonnegative scalar.")
    delta = np.float64(delta)
    hessian_floor = np.float64(hessian_floor)

    def huber_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact Huber gradient and optionally floored curvature."""
        residual = _regression_residual(yhat, dtrain, "Huber")
        grad = np.clip(residual, -delta, delta)
        hess = np.maximum((np.abs(residual) <= delta).astype(np.float64), hessian_floor)
        return grad, hess

    return huber_loss


def PseudoHuberLoss(delta: float = 1.0) -> Callable:
    """
    Smooth robust regression loss: delta**2 * (sqrt(1 + (e / delta)**2) - 1),
    where e = prediction - target.

    The gradient tends to +/-delta in the tails. Unlike piecewise Huber loss,
    the Hessian is smooth and mathematically positive at every finite residual.
    Returns exact derivatives, without a Hessian floor or surrogate curvature.
    Tail curvature can underflow to zero in float64; small learning rates,
    regularisation, target scaling, and max_delta_step can help stabilise training.

    Args:
        delta (float): Finite, positive smoothing scale in target units.

    Single-target inputs and residuals must be finite. Dataset sample weights
    are not applied automatically.
    """
    if not np.isscalar(delta) or not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite, positive scalar.")
    delta = np.float64(delta)

    def pseudo_huber_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact Pseudo-Huber derivatives using ratios bounded by one."""
        residual = _regression_residual(yhat, dtrain, "Pseudo-Huber")
        absolute = np.abs(residual)
        ratio = np.minimum(absolute, delta) / np.maximum(absolute, delta)
        norm = np.hypot(1.0, ratio)
        near = absolute <= delta
        grad = np.where(near, residual / norm, np.sign(residual) * (delta / norm))
        hess = np.where(near, 1 / norm, ratio / norm)**3
        return grad, hess

    return pseudo_huber_loss


def QuantileLoss(alpha: float = 0.5) -> Callable:
    """
    Quantile (pinball) regression loss for a single conditional quantile.

    For r = target - prediction, the loss is alpha * r when r >= 0 and
    (1 - alpha) * (-r) otherwise. Larger alpha penalises underprediction more
    heavily. At alpha = 0.5 this is half the absolute error and targets a median.

    Args:
        alpha (float): Finite quantile level, strictly between 0 and 1.

    Returns an exact subgradient and unit surrogate curvature, not the true
    Hessian (which is zero away from zero residual and undefined at zero).
    Selects subgradient zero at an exact prediction. Custom callbacks do not
    perform the residual-quantile leaf updates used by native quantile objectives,
    so convergence and fitted trees can differ. Scale targets, tune the learning
    rate, and allow sufficient rounds.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Train separate models for separate quantiles; crossings are possible.
    Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be a finite scalar strictly between 0 and 1.")
    alpha = np.float64(alpha)

    def quantile_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the pinball subgradient and unit surrogate curvature."""
        residual = _regression_residual(yhat, dtrain, "Quantile")
        grad = np.where(residual < 0, -alpha, np.where(residual > 0, 1 - alpha, 0.0))
        return grad, np.ones_like(residual)

    return quantile_loss


def FairLoss(c: float = 1.0) -> Callable:
    """
    Fair regression loss: c**2 * (abs(e) / c - log1p(abs(e) / c)),
    where e = prediction - target.

    The loss is symmetric, twice continuously differentiable, and approximately
    half squared error near zero. Its gradient approaches +/-c in the tails.
    Returns exact analytic derivatives, without a Hessian floor or surrogate.
    Tail curvature can underflow to zero in float64. Small learning rates,
    regularisation, target scaling, and max_delta_step can help stabilise training.

    Args:
        c (float): Finite, positive robustness scale in target units.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(c) or not np.isfinite(c) or c <= 0:
        raise ValueError("c must be a finite, positive scalar.")
    c = np.float64(c)

    def fair_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact Fair gradient and Hessian using bounded ratios."""
        residual = _regression_residual(yhat, dtrain, "Fair")
        absolute = np.abs(residual)
        ratio = np.minimum(absolute, c) / np.maximum(absolute, c)
        denominator = 1 + ratio
        near = absolute <= c
        grad = np.where(near, residual / denominator, np.sign(residual) * (c / denominator))
        hess = np.where(near, 1 / denominator, ratio / denominator)**2
        return grad, hess

    return fair_loss


def AsymmetricHuberLoss(
    tau: float = 0.5, delta: float = 1.0, hessian_floor: float = 1.0,
) -> Callable:
    """
    Asymmetrically weighted Huber regression loss.

    For e = prediction - target, multiply ordinary Huber loss by 2*tau for
    underprediction and 2*(1-tau) for overprediction. At tau=0.5 this is exactly
    ordinary Huber, not half Huber. Larger tau penalises underprediction more.
    In the quadratic region this equals ExpectileLoss at the same tau.
    Finite delta does not generally target a specified quantile or expectile.

    Args:
        tau (float): Finite asymmetry level, strictly between 0 and 1.
        delta (float): Finite, positive transition threshold in target units.
        hessian_floor (float): Finite, nonnegative floor on ordinary Huber
            curvature BEFORE asymmetry weighting. The default supplies weighted
            unit surrogate curvature. Use 0.0 for analytic curvature away from
            the kinks, but zero-curvature tails can stall training.

    At zero residual the second derivative is undefined unless tau=0.5; we use
    the underprediction-side curvature. At abs(e)=delta we use the quadratic
    side before applying the floor. The gradient is exact for every floor.
    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Nonrepresentable derivatives raise ValueError rather than clipping.
    Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(tau) or not np.isfinite(tau) or not 0 < tau < 1:
        raise ValueError("tau must be a finite scalar strictly between 0 and 1.")
    tau = np.float64(tau)
    base_loss = HuberLoss(delta=delta, hessian_floor=hessian_floor)

    def asymmetric_huber_loss(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact weighted gradient and optionally floored curvature."""
        grad, hess = base_loss(yhat, dtrain)
        # Clipping to a positive delta preserves the residual's sign.
        factor = 2 * np.where(grad <= 0, tau, 1 - tau)
        with np.errstate(over="ignore", invalid="ignore"):
            grad = factor * grad
            hess = factor * hess
        if not (np.all(np.isfinite(grad)) and np.all(np.isfinite(hess))):
            raise ValueError("Asymmetric Huber derivatives overflow float64; scale targets or reduce delta and hessian_floor.")
        return grad, hess

    return asymmetric_huber_loss