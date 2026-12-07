import numpy as np
from scipy.special import huber
from bokbokbok.utils.functions import _regression_residual, _squared_log_inputs

from typing import Callable, TYPE_CHECKING, Union

if TYPE_CHECKING:
    import xgboost as xgb

def LogCoshMetric(XGBoost: bool = False) -> Callable:
    """
    Calculates the [Log Cosh Error](https://openreview.net/pdf?id=rkglvsC9Ym) as an alternative to
    Mean Absolute Error.
    Args:
        XGBoost (Bool): Set to True if using XGBoost. We assume LightGBM as default use.
                        Note that you should also set `maximize=False` in the XGBoost train function

    """
    def log_cosh_error(
        yhat: np.ndarray, 
        dtrain: "xgb.DMatrix", 
        XGBoost: bool = XGBoost
        ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """
        Log Cosh Error.

        yhat: Predictions
        dtrain: The XGBoost / LightGBM dataset
        XGBoost (Bool): If XGBoost is to be implemented
        """

        y = dtrain.get_label()
        abs_error = np.abs(yhat - y)
        # Overflow-free form of log(cosh(x)); np.cosh overflows for |x| > ~710
        elements = abs_error + np.log1p(np.exp(-2 * abs_error)) - np.log(2)
        if XGBoost:
            return "LogCosh", float(np.sum(elements) / len(y))
        else:
            return "LogCosh", float(np.sum(elements) / len(y)), False

    return log_cosh_error


def RMSPEMetric(XGBoost: bool = False) -> Callable:
    """
    Calculates the Root Mean Squared Percentage Error:
    https://www.kaggle.com/c/optiver-realized-volatility-prediction/overview/evaluation

    The corresponding Loss function is Squared Percentage Error.
    Args:
        XGBoost (Bool): Set to True if using XGBoost. We assume LightGBM as default use.
                        Note that you should also set `maximize=False` in the XGBoost train function

    """
    def RMSPE(
        yhat: np.ndarray, 
        dtrain: "xgb.DMatrix", 
        XGBoost: bool = XGBoost) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """
        Root Mean Squared Percentage Error.
        All input labels are required to be non-zero.

        yhat: Predictions
        dtrain: The XGBoost / LightGBM dataset
        XGBoost (Bool): If XGBoost is to be implemented
        """

        y = dtrain.get_label()
        if np.any(y == 0):
            raise ValueError("RMSPE is undefined for zero labels.")
        elements = ((y - yhat) / y) ** 2
        if XGBoost:
            return "RMSPE", float(np.sqrt(np.sum(elements) / len(y)))
        else:
            return "RMSPE", float(np.sqrt(np.sum(elements) / len(y))), False

    return RMSPE


def ExpectileMetric(tau: float = 0.5, XGBoost: bool = False) -> Callable:
    """
    Mean asymmetric squared error, to be used with ExpectileLoss.

    The loss is tau * (y - prediction)**2 for underprediction and
    (1 - tau) * (y - prediction)**2 for overprediction. At tau = 0.5 this is
    half the mean squared error. Dataset sample weights are not applied automatically.

    Args:
        tau (float): Expectile level, strictly between 0 and 1.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.
    """
    if not 0 < tau < 1:
        raise ValueError("tau must be strictly between 0 and 1.")

    def expectile_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return the mean expectile loss, which should be minimised."""
        residual = np.asarray(yhat, dtype=np.float64) - np.asarray(dtrain.get_label(), dtype=np.float64)
        weight = np.where(residual <= 0, tau, 1 - tau)
        score = float(np.mean(weight * residual**2))
        name = f"Expectile_tau{tau}"
        if XGBoost:
            return name, score
        return name, score, False

    return expectile_metric


def LINEXMetric(a: float = 1.0, XGBoost: bool = False) -> Callable:
    """
    Mean linear-exponential loss, to be used with LINEXLoss.

    For e = prediction - target the loss is exp(a * e) - a * e - 1.
    Positive a penalises overprediction more heavily; negative a penalises
    underprediction more heavily. Dataset sample weights are not applied automatically.

    Args:
        a (float): Finite, nonzero asymmetry parameter, matching the objective.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.

    Near-zero errors are evaluated without cancellation. Nonfinite calculations
    raise ValueError rather than clipping; scale targets or reduce abs(a).
    """
    if not np.isscalar(a) or not np.isfinite(a) or a == 0:
        raise ValueError("a must be a finite, nonzero scalar.")
    a = np.float64(a)

    def linex_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return the mean LINEX loss, which should be minimised."""
        with np.errstate(over="ignore", invalid="ignore"):
            error = np.asarray(yhat, dtype=np.float64) - np.asarray(dtrain.get_label(), dtype=np.float64)
            scaled_error = a * error
            elements = np.expm1(scaled_error) - scaled_error
            # expm1(t) - t still cancels for tiny t. This series has relative
            # truncation error below 4e-19 for abs(t) < 1e-3.
            small = np.abs(scaled_error) < 1e-3
            t = scaled_error[small]
            elements[small] = t * t * (0.5 + t * (1/6 + t * (1/24 + t * (1/120 + t/720))))
            # Divide before summing so a finite mean need not have a finite sum.
            score = float(np.sum(elements / elements.size))
        if not (np.all(np.isfinite(scaled_error)) and
                np.all(np.isfinite(elements)) and np.isfinite(score)):
            raise ValueError("LINEX requires finite calculations; scale targets or reduce abs(a).")
        name = f"LINEX_a{a}"
        if XGBoost:
            return name, score
        return name, score, False

    return linex_metric


def RMSLEMetric(XGBoost: bool = False) -> Callable:
    """
    Root Mean Squared Log Error, to be used with SLELoss.

    Returns sqrt(mean((log1p(prediction) - log1p(target))**2)), without the
    objective's factor of one half. Labels must be finite and nonnegative.
    Predictions are on the original scale. Finite predictions below -1 + 1e-6
    are floored there without mutating caller data, matching the objective.
    Negative predictions above the floor retain their signed log1p values,
    an extension of the usual nonnegative-prediction RMSLE.
    Dataset sample weights are not applied automatically.

    Args:
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.
    """
    def rmsle_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return RMSLE, which should be minimised."""
        prediction, y = _squared_log_inputs(yhat, dtrain)
        difference = np.log1p(prediction) - np.log1p(y)
        score = float(np.sqrt(np.mean(difference**2)))
        if XGBoost:
            return "RMSLE", score
        return "RMSLE", score, False

    return rmsle_metric


def HuberMetric(delta: float = 1.0, XGBoost: bool = False) -> Callable:
    """
    Mean Huber loss, to be used with HuberLoss at the same delta.

    The per-sample loss is e**2 / 2 when abs(e) <= delta and
    delta * (abs(e) - delta / 2) otherwise, for e = prediction - target.
    This is ordinary Huber loss, not the smooth pseudo-Huber approximation.
    Dataset sample weights are not applied automatically.

    Args:
        delta (float): Finite, positive transition threshold in target units.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Nonfinite losses raise ValueError with scaling advice instead of clipping.
    """
    if not np.isscalar(delta) or not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite, positive scalar.")
    delta = np.float64(delta)

    def huber_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return the arithmetic mean Huber loss, which should be minimised."""
        residual = _regression_residual(yhat, dtrain, "Huber")
        with np.errstate(over="ignore", invalid="ignore"):
            elements = huber(delta, residual)
            score = float(np.sum(elements / elements.size))
        if not (np.all(np.isfinite(elements)) and np.isfinite(score)):
            raise ValueError("Huber loss overflows float64; scale targets or reduce delta.")
        name = f"Huber_delta{delta}"
        if XGBoost:
            return name, score
        return name, score, False

    return huber_metric


def PseudoHuberMetric(delta: float = 1.0, XGBoost: bool = False) -> Callable:
    """
    Mean Pseudo-Huber loss, to be used with PseudoHuberLoss at the same delta.

    Reports the mean of delta**2 * (sqrt(1 + (e / delta)**2) - 1), without a
    square root or further normalisation. Rationalised calculations avoid
    cancellation near zero and unnecessary overflow in the tails.

    Args:
        delta (float): Finite, positive smoothing scale in target units.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Nonrepresentable per-sample losses raise ValueError rather than clipping.
    Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(delta) or not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite, positive scalar.")
    delta = np.float64(delta)

    def pseudo_huber_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return the arithmetic mean Pseudo-Huber loss."""
        residual = _regression_residual(yhat, dtrain, "Pseudo-Huber")
        absolute = np.abs(residual)
        ratio = np.minimum(absolute, delta) / np.maximum(absolute, delta)
        norm = np.hypot(1.0, ratio)
        near = absolute <= delta
        elements = np.empty_like(residual)
        with np.errstate(over="ignore", invalid="ignore"):
            # Rationalise sqrt(1 + t**2) - 1 and multiply only after division.
            elements[near] = absolute[near] * (absolute[near] / (norm[near] + 1))
            elements[~near] = delta * (absolute[~near] / (norm[~near] + ratio[~near]))
            score = float(np.sum(elements / elements.size))
        if not (np.all(np.isfinite(elements)) and np.isfinite(score)):
            raise ValueError("Pseudo-Huber loss overflows float64; scale targets or reduce delta.")
        name = f"PseudoHuber_delta{delta}"
        if XGBoost:
            return name, score
        return name, score, False

    return pseudo_huber_metric


def QuantileMetric(alpha: float = 0.5, XGBoost: bool = False) -> Callable:
    """
    Mean quantile (pinball) loss, to be used with QuantileLoss at the same alpha.

    For r = target - prediction, the loss is alpha * r for r >= 0 and
    (1 - alpha) * (-r) otherwise. At alpha = 0.5 this is half the mean absolute
    error, not the full MAE. No square root or further normalisation is applied.

    Args:
        alpha (float): Finite quantile level, strictly between 0 and 1.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be a finite scalar strictly between 0 and 1.")
    alpha = np.float64(alpha)

    def quantile_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return the arithmetic mean pinball loss, which should be minimised."""
        residual = _regression_residual(yhat, dtrain, "Quantile")
        elements = np.where(residual < 0, -alpha, 1 - alpha) * residual
        with np.errstate(over="ignore", invalid="ignore"):
            score = float(np.sum(elements / elements.size))
        if not np.isfinite(score):
            raise ValueError("Quantile loss overflows float64; scale predictions and labels.")
        name = f"Quantile_alpha{alpha}"
        if XGBoost:
            return name, score
        return name, score, False

    return quantile_metric


def FairMetric(c: float = 1.0, XGBoost: bool = False) -> Callable:
    """
    Mean Fair loss, to be used with FairLoss at the same c.

    Reports the mean of c**2 * (abs(e) / c - log1p(abs(e) / c)), without a
    square root or further normalisation. Stable evaluation avoids cancellation
    near zero and unnecessary overflow in intermediate calculations.

    Args:
        c (float): Finite, positive robustness scale in target units.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Nonrepresentable per-sample losses raise ValueError rather than clipping.
    Dataset sample weights are not applied automatically.
    """
    if not np.isscalar(c) or not np.isfinite(c) or c <= 0:
        raise ValueError("c must be a finite, positive scalar.")
    c = np.float64(c)
    coefficients = [(-1.0)**k / (k + 2) for k in range(17)]

    def fair_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return the arithmetic mean Fair loss, which should be minimised."""
        residual = _regression_residual(yhat, dtrain, "Fair")
        absolute = np.abs(residual)
        near = absolute <= c
        t = absolute[near] / c
        factor = np.empty_like(t)
        small = t <= 0.125
        # (t - log1p(t)) / t**2, with relative truncation error < 6e-17.
        factor[small] = np.polynomial.polynomial.polyval(t[small], coefficients)
        factor[~small] = (t[~small] - np.log1p(t[~small])) / t[~small]**2
        r = c / absolute[~near]
        correction = np.zeros_like(r)
        nonzero = r > 0
        # log1p(1/r) = log1p(r) - log(r), without overflowing the inverse.
        correction[nonzero] = r[nonzero] * (np.log1p(r[nonzero]) - np.log(r[nonzero]))
        elements = np.empty_like(residual)
        with np.errstate(over="ignore", invalid="ignore"):
            elements[near] = absolute[near] * (absolute[near] * factor)
            elements[~near] = c * (absolute[~near] * (1 - correction))
            score = float(np.sum(elements / elements.size))
        if not (np.all(np.isfinite(elements)) and np.isfinite(score)):
            raise ValueError("Fair loss overflows float64; scale targets or reduce c.")
        name = f"Fair_c{c}"
        if XGBoost:
            return name, score
        return name, score, False

    return fair_metric


def AsymmetricHuberMetric(
    tau: float = 0.5, delta: float = 1.0, XGBoost: bool = False,
) -> Callable:
    """
    Mean asymmetric Huber loss, matching AsymmetricHuberLoss at the same tau/delta.

    Multiplies ordinary Huber loss by 2*tau for underprediction and 2*(1-tau)
    for overprediction. At tau=0.5 this is ordinary mean Huber loss. No square
    root or further normalisation is applied. The objective's curvature floor
    does not change this metric.

    Args:
        tau (float): Finite asymmetry level, strictly between 0 and 1.
        delta (float): Finite, positive transition threshold in target units.
        XGBoost (Bool): Set to True for XGBoost and use maximize=False when training.

    Inputs and residuals must be finite, matching, nonempty 1-D arrays.
    Stable multiplication preserves representable weighted losses even when
    the unweighted loss overflows. Nonrepresentable per-sample losses raise
    ValueError rather than clipping. Dataset weights are not applied automatically.
    """
    if not np.isscalar(tau) or not np.isfinite(tau) or not 0 < tau < 1:
        raise ValueError("tau must be a finite scalar strictly between 0 and 1.")
    if not np.isscalar(delta) or not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be a finite, positive scalar.")
    tau = np.float64(tau)
    delta = np.float64(delta)

    def asymmetric_huber_metric(
        yhat: np.ndarray,
        dtrain: "xgb.DMatrix",
    ) -> Union[tuple[str, float], tuple[str, float, bool]]:
        """Return arithmetic mean asymmetric Huber loss, which is minimised."""
        residual = _regression_residual(yhat, dtrain, "Asymmetric Huber")
        absolute = np.abs(residual)
        weight = np.where(residual <= 0, tau, 1 - tau)
        near = absolute <= delta
        elements = np.empty_like(residual)
        tail = absolute[~near] - delta / 2
        smaller = np.minimum(delta, tail)
        larger = np.maximum(delta, tail)
        factor = 2 * weight[~near]
        with np.errstate(over="ignore", invalid="ignore"):
            elements[near] = absolute[near] * (weight[near] * absolute[near])
            # Shrink the larger factor first, or grow the smaller factor first.
            elements[~near] = np.where(factor <= 1, (factor * larger) * smaller,
                                       (factor * smaller) * larger)
            score = float(np.sum(elements / elements.size))
        if not (np.all(np.isfinite(elements)) and np.isfinite(score)):
            raise ValueError("Asymmetric Huber loss overflows float64; scale targets or reduce delta.")
        name = f"AsymmetricHuber_tau{tau}_delta{delta}"
        if XGBoost:
            return name, score
        return name, score, False

    return asymmetric_huber_metric