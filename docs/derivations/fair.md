## Fair Loss

Fair is a symmetric, robust regression loss. It behaves approximately like half squared error near zero and becomes approximately linear for large errors. For error *e* = *prediction* - *target* and a finite, positive scale *c*, the definition is:

<img src="https://latex.codecogs.com/svg.latex?L_c(e)&space;=&space;c^2\left(\frac{|e|}{c}-\log\left(1&plus;\frac{|e|}{c}\right)\right)" title="L_c(e) = c^2 (abs(e) / c - log(1 + abs(e) / c))" />

The Gradient and Hessian with respect to the prediction are:

<img src="https://latex.codecogs.com/svg.latex?G_c(e)&space;=&space;\frac{ce}{c&plus;|e|},&space;\qquad&space;H_c(e)&space;=&space;\left(\frac{c}{c&plus;|e|}\right)^2" title="G_c(e) = c * e / (c + abs(e)), H_c(e) = (c / (c + abs(e)))^2" />

The Gradient tends to ±*c* in the tails, reducing the influence of large target errors. The loss is twice continuously differentiable, including at zero, where its loss and Gradient are zero and its Hessian is 1. Its mathematical Hessian is positive at every finite residual, making it strictly convex in the prediction.

Unlike [Huber loss](huber.md), there is no abrupt curvature change at a threshold. Fair is also distinct from [Pseudo-Huber loss](pseudo_huber.md): at an error of magnitude *c*, Fair has Gradient magnitude *c* / 2 and Hessian 1 / 4. The corresponding Pseudo-Huber values at its scale are *delta* / sqrt(2) and 1 / (2 sqrt(2)).

`FairLoss` returns the **exact analytic derivatives**, without a Hessian floor or surrogate curvature. In floating-point arithmetic, tail Hessians can underflow to zero. Even before underflow, a small Hessian can create a very large Newton update. Scale targets, choose *c* in target units, and consider a small learning rate, regularisation, and `max_delta_step`.

### Stable evaluation

Direct evaluation can overflow in `c**2`, `abs(e) / c`, or `c + abs(e)`, even when the result is representable. It can also lose small losses through cancellation. Derivatives use ratios no larger than 1, splitting at `abs(e) = c`, to avoid these unnecessary intermediate overflows.

For `t = abs(e) / c` near zero, the metric uses:

<img src="https://latex.codecogs.com/svg.latex?L_c(e)&space;=&space;e^2\left(\frac{1}{2}-\frac{t}{3}&plus;\frac{t^2}{4}-\frac{t^3}{5}&plus;\cdots\right)" title="L_c(e) = e^2 (1/2 - t/3 + t^2/4 - t^3/5 + ...)" />

It evaluates 17 terms when `t <= 1/8`. The alternating-series remainder gives a relative truncation error below `6e-17` in this region, excluding floating-point rounding. For larger errors up to *c*, subtraction is sufficiently well-conditioned for the direct scaled expression.

In the tails, let `r = c / abs(e)`. The equivalent loss is `c * abs(e) * (1 - r * log1p(1 / r))`. The implementation evaluates the logarithm as `log1p(r) - log(r)` for nonzero `r`, and uses the limiting factor 1 if `r` underflows to zero. Multiplication order avoids unnecessary overflow without clipping.

Both callbacks reuse validation for matching, nonempty 1-D arrays and finite float64 residuals, without mutating caller data. Nonfinite inputs, residual overflow, and nonrepresentable per-sample metric losses raise `ValueError`. Values below float64 range may round to zero.

### Metric and usage

`FairMetric(c=1.0)` reports the arithmetic mean of the same Fair losses, without a square root or further normalisation. It divides before summing to avoid overflowing an otherwise representable mean. Use the same `c` in the objective and metric.

Larger *c* approaches half squared error on fixed data. Smaller *c* downweights target outliers sooner and reduces the limiting Gradient magnitude. The fitted location need not be the conditional mean or a specified quantile for asymmetric data. Bounded gradients do not protect against every form of contamination, particularly high-leverage feature values. The name describes a robust residual penalty, not a demographic fairness constraint.

The definition and derivatives match [LightGBM's native `fair` objective](https://github.com/microsoft/LightGBM/blob/master/src/objective/regression_objective.hpp), with `fair_c` corresponding to `c`. Native initialisation and sample-weight handling can differ from custom callbacks. Predictions use the original regression scale, without an inverse link. Dataset sample weights are not applied automatically.

See the [LightGBM and XGBoost tutorial](../tutorials/fair_loss.ipynb).
