## Quantile (Pinball) Loss

Quantile regression targets a conditional quantile rather than the conditional mean. For a finite level *alpha* strictly between 0 and 1 and residual *r* = *target* - *prediction*, the pinball loss is:

<img src="https://latex.codecogs.com/svg.latex?L_{\alpha}(r)&space;=&space;\begin{cases}\alpha&space;r,&space;r&space;\geq&space;0\\(1-\alpha)(-r),&space;r&space;&lt;&space;0\end{cases}" title="L_alpha(r) = alpha * r for r >= 0; (1 - alpha) * (-r) otherwise" />

Higher levels penalise underprediction more heavily and target upper quantiles. Lower levels target lower quantiles. At *alpha* = 0.5 the loss is **half the absolute error**, and a population minimiser is a conditional median. This is different from [Expectile loss](expectile.md), which uses error magnitudes in its Gradient and targets the conditional mean at level 0.5.

With error *e* = *prediction* - *target*, a subgradient with respect to the prediction is:

<img src="https://latex.codecogs.com/svg.latex?G_{\alpha}(e)&space;=&space;\begin{cases}-\alpha,&space;e&space;&lt;&space;0\\0,&space;e&space;=&space;0\\1-\alpha,&space;e&space;&gt;&space;0\end{cases}" title="G_alpha(e) = -alpha for e < 0; 0 for e = 0; 1 - alpha for e > 0" />

At zero residual the derivative is undefined. Every value in the interval from -*alpha* to 1 - *alpha* is a valid subgradient; this callback selects zero, so perfect predictions do not receive a nonzero update signal.

### Surrogate curvature and custom-objective limitations

The true second derivative is zero away from zero residual and undefined at zero. Returning it to a Newton-style tree learner would prevent useful updates. `QuantileLoss` therefore returns **unit surrogate curvature** with the exact selected subgradient. The reported ones are not analytic Hessians.

This follows the curvature convention in [LightGBM's quantile gradient calculation](https://github.com/microsoft/LightGBM/blob/master/src/objective/regression_objective.hpp), but does **not** reproduce its complete native objective. Native quantile objectives also initialise scores and update leaf outputs using quantiles of residuals. These dataset-style custom callbacks only supply gradients and curvature, so their fitted trees, precision near a kink, and convergence can differ. The selected subgradient at exact equality can also differ from a native implementation.

Use validation pinball loss for early stopping. Shallow trees and sizeable leaves can reduce overfitting, especially for tail quantiles. More boosting rounds alone may worsen held-out calibration. With constant step sizes, subgradient updates can oscillate near a quantile rather than reaching it exactly.

Because the Gradient is bounded and does not scale with the error magnitude, large target units can require many updates. Centre and scale large targets using training-only statistics, then undo the transformation on predictions. Tune the learning rate and allow enough rounds. For production workflows that need native leaf-wise quantile optimisation, consider LightGBM's `objective="quantile"` or XGBoost's `objective="reg:quantileerror"`.

### Metric, calibration, and intervals

`QuantileMetric(alpha=0.5)` returns the arithmetic mean pinball loss, without a square root or further normalisation. Use the same `alpha` in the objective and metric. It agrees with scikit-learn's `mean_pinball_loss` and with XGBoost's native quantile metric for a single level.

A population minimiser is an *alpha*-quantile, but it need not be unique for discrete distributions. On a continuous, well-calibrated conditional distribution, approximately an *alpha* fraction of targets should lie below the prediction. Finite-sample fitted models do not guarantee this coverage. With ties or discrete targets, the fraction at or below a valid quantile need not equal *alpha*.

Train separate models for separate quantiles. Their predictions may cross; these callbacks do not enforce monotonicity across levels. For example, separately fitted 0.1 and 0.9 quantiles are nominal endpoints for an 80% interval, not a coverage guarantee. Inspect crossing rates, validation coverage, and interval widths before interpreting outputs as intervals. No conformal calibration is applied automatically.

Both callbacks validate matching, nonempty 1-D inputs and finite float64 residuals without mutating caller data. Nonfinite inputs and residual overflow raise `ValueError`. The metric divides before summing to avoid overflowing an otherwise representable mean. Dataset sample weights are not applied automatically.

See the [LightGBM and XGBoost tutorial](../tutorials/quantile_loss.ipynb).
