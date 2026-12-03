## LINEX (Linear-Exponential) Loss

LINEX is an asymmetric regression loss. With error *e* = *prediction* - *target* and a finite, nonzero parameter *a*, we use:

<img src="https://latex.codecogs.com/svg.latex?L_a(e)&space;=&space;\exp(ae)&space;-&space;ae&space;-&space;1" title="L_a(e) = exp(ae) - ae - 1" />

For positive *a*, overprediction has exponential cost and underprediction has approximately linear cost in the far tail. Negative *a* reverses the direction. Larger absolute values increase the asymmetry at a fixed error scale. This is different from [Expectile Loss](expectile.md), which has quadratic cost on both sides.

The Gradient and Hessian with respect to the prediction are:

<img src="https://latex.codecogs.com/svg.latex?G_a&space;=&space;a(\exp(ae)&space;-&space;1),&space;\qquad&space;H_a&space;=&space;a^2\exp(ae)" title="G_a = a (exp(ae) - 1), H_a = a^2 exp(ae)" />

For nonzero *a* and finite real errors, the mathematical Hessian is positive, so the loss is strictly convex in the prediction. At zero error, the loss and Gradient are zero and the Hessian is *a* squared. A local expansion gives:

<img src="https://latex.codecogs.com/svg.latex?L_a(e)&space;=&space;\frac{a^2e^2}{2}&space;&plus;&space;\frac{a^3e^3}{6}&space;&plus;&space;O(e^4)" title="L_a(e) = a^2 e^2 / 2 + a^3 e^3 / 6 + O(e^4)" />

There is no normalisation by *a* squared. Setting *a* = 0 would make the loss identically zero, so both factories reject it.

### What does the prediction estimate?

When the conditional exponential moment exists, minimising expected LINEX loss gives:

<img src="https://latex.codecogs.com/svg.latex?m_a(x)&space;=&space;-\frac{1}{a}\log\mathbb{E}[\exp(-aY)\mid&space;X=x]" title="m_a(x) = -log E[exp(-aY) | X=x] / a" />

Positive *a* targets a value at or below the conditional mean, while negative *a* targets a value at or above it. This is not a quantile and does not guarantee percentile coverage.

### Numerical behaviour and scaling

`LINEXLoss` and `LINEXMetric` use float64 calculations. The Gradient uses `expm1` to avoid cancellation; the metric additionally uses a sixth-order Taylor expansion when the absolute scaled error is below 0.001. The metric returns the arithmetic mean of the per-sample losses. Neither callback applies dataset sample weights automatically.

Exponential growth cannot remain representable for arbitrary errors. Nonfinite intermediate calculations or results raise `ValueError` with scaling advice, rather than silently clipping the objective. For example, *a* = 1 with an error of 1000 is outside the supported floating-point range. In the opposite tail the Hessian can underflow to zero, and near-zero curvature can cause large Newton steps. Scale targets, choose a suitable absolute value of *a*, and consider the libraries' `max_delta_step` setting.

If targets are standardised by subtracting a training-set centre and dividing by a positive scale *s*, a parameter used on standardised errors corresponds to that parameter divided by *s* in the original units. Add the centre and multiply by the scale when converting predictions back.

Use the same *a* in the objective and metric. See the [LightGBM and XGBoost tutorial](../tutorials/linex_loss.ipynb).
