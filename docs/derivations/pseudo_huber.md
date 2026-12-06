## Pseudo-Huber Loss

Pseudo-Huber is a smooth, symmetric approximation to [Huber loss](huber.md). It is approximately half squared error near zero and approximately linear in the tails. For error *e* = *prediction* - *target* and a finite, positive smoothing scale *delta*, the definition is:

<img src="https://latex.codecogs.com/svg.latex?L_{\delta}(e)&space;=&space;\delta^2\left(\sqrt{1&plus;(e/\delta)^2}-1\right)" title="L_delta(e) = delta^2 (sqrt(1 + (e / delta)^2) - 1)" />

The Gradient and Hessian with respect to the prediction are:

<img src="https://latex.codecogs.com/svg.latex?G_{\delta}(e)&space;=&space;\frac{e}{\sqrt{1&plus;(e/\delta)^2}},&space;\qquad&space;H_{\delta}(e)&space;=&space;\left(1&plus;(e/\delta)^2\right)^{-3/2}" title="G_delta(e) = e / sqrt(1 + (e / delta)^2), H_delta(e) = (1 + (e / delta)^2)^(-3/2)" />

The Gradient smoothly approaches ±*delta* in the tails. The mathematical Hessian is positive for every finite residual, making the loss strictly convex in the prediction. At zero error, the loss and Gradient are zero and the Hessian is 1.

Unlike ordinary Huber loss, there is no abrupt curvature change at ±*delta*. At either of those residuals, the Hessian is `1 / (2 * sqrt(2))`, not 1 or 0. For the same *delta*, the two losses are not numerically identical.

`PseudoHuberLoss` returns the **exact analytic derivatives**, without a curvature floor or the unit surrogate curvature used by `HuberLoss` by default. In floating-point arithmetic the Hessian can underflow to zero in sufficiently distant tails. Small positive Hessians can also produce very large Newton updates. Scale targets appropriately, tune *delta*, and consider a small learning rate, regularisation, and `max_delta_step`.

### Stable evaluation

The direct formula can overflow while squaring a large ratio or lose tiny losses through subtraction of nearly equal numbers. Rationalising the loss gives:

<img src="https://latex.codecogs.com/svg.latex?L_{\delta}(e)&space;=&space;\frac{e^2}{\sqrt{1&plus;(e/\delta)^2}&plus;1}" title="L_delta(e) = e^2 / (sqrt(1 + (e / delta)^2) + 1)" />

The implementation splits calculations into two regions. It uses `abs(e) / delta` near zero and `delta / abs(e)` in the tails, so every ratio is at most 1. `hypot` and division-before-multiplication avoid unnecessary overflow without clipping the loss or its derivatives. This also preserves small, representable losses when *delta* is much larger than the error.

Both callbacks reuse Huber-family validation for matching, nonempty 1-D arrays and finite float64 residuals, without mutating caller data. Nonfinite inputs, residual overflow, and nonrepresentable per-sample metric losses raise `ValueError`. A mathematically positive Hessian or loss can still round to zero below floating-point range.

### Metric and usage

`PseudoHuberMetric(delta=1.0)` reports the arithmetic mean of the same Pseudo-Huber losses, without a square root or further normalisation. It divides before summing to avoid overflowing an otherwise representable mean. Use the same `delta` in the objective and metric.

The parameter is measured in target units, not probabilities. Large *delta* approaches half squared error on fixed data; smaller values put more errors in the approximately linear regime and reduce the limiting gradient magnitude. Bounded gradients reduce the influence of target outliers, but do not protect against every form of contamination, particularly high-leverage feature values.

XGBoost's native `reg:pseudohubererror` uses the same loss formulation, with `huber_slope` corresponding to `delta`. Predictions from these callbacks are on the original regression scale. Dataset sample weights are not applied automatically.

See the [LightGBM and XGBoost tutorial](../tutorials/pseudo_huber_loss.ipynb) and the [SciPy definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.pseudo_huber.html).
