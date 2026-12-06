## Huber Loss

Huber loss is a symmetric, robust regression loss. It behaves like half squared error for small residuals and like a scaled absolute error for large residuals. The transition parameter *delta* must be finite and positive, and is measured in target units.

For error *e* = *prediction* - *target*, the loss is:

<img src="https://latex.codecogs.com/svg.latex?L_{\delta}(e)&space;=&space;\begin{cases}\frac{1}{2}e^2,&space;|e|&space;\leq&space;\delta\\\delta(|e|-\frac{1}{2}\delta),&space;|e|&space;&gt;&space;\delta\end{cases}" title="L_delta(e) = e^2 / 2 for abs(e) <= delta; delta (abs(e) - delta / 2) otherwise" />

The Gradient with respect to the prediction is bounded:

<img src="https://latex.codecogs.com/svg.latex?G_{\delta}(e)&space;=&space;\begin{cases}e,&space;|e|&space;\leq&space;\delta\\\delta\operatorname{sign}(e),&space;|e|&space;&gt;&space;\delta\end{cases}" title="G_delta(e) = e for abs(e) <= delta; delta sign(e) otherwise" />

Away from the transition points, the exact Hessian is:

<img src="https://latex.codecogs.com/svg.latex?H_{\delta}(e)&space;=&space;\begin{cases}1,&space;|e|&space;&lt;&space;\delta\\0,&space;|e|&space;&gt;&space;\delta\end{cases}" title="H_delta(e) = 1 for abs(e) < delta; 0 for abs(e) > delta" />

The loss is convex and continuously differentiable, but its second derivative is undefined at *e* = ±*delta*. At equality we select the quadratic side's curvature of 1.

### Curvature supplied to boosting

Zero Hessians in the tails can prevent tree learners from finding valid splits or making updates, especially when every initial residual lies in a tail. `HuberLoss(delta=1.0, hessian_floor=1.0)` therefore defaults to **unit surrogate curvature** for every sample. This matches the approach in [LightGBM's built-in Huber objective](https://github.com/microsoft/LightGBM/blob/master/src/objective/regression_objective.hpp).

More generally, the callback returns the maximum of the selected piecewise Hessian and `hessian_floor`. The floor must be finite and nonnegative. It does not change the Huber loss or its exact Gradient, only the curvature used to construct trees.

- `hessian_floor=1.0`, the default, avoids zero curvature and upper-bounds the loss's curvature.
- `hessian_floor=0.0` returns the exact Hessian away from the transition points, but may stall training in the tails.
- Intermediate positive values supply smaller tail curvature and may require more regularisation or a step-size cap. Values above 1 increase the curvature for all samples.

This is **not pseudo-Huber loss**: the piecewise objective and clipped Gradient are not smoothed. The curvature approximation is explicit and configurable.

### Metric and practical use

`HuberMetric(delta=1.0)` returns the arithmetic mean of the same per-sample Huber losses, with no square root or additional normalisation. Use the same `delta` in the objective and metric. Predictions remain on the original regression scale.

Large *delta* approaches half squared error on a fixed dataset; small *delta* puts more errors into the linear regime. The bounded Gradient reduces the influence of large target errors, but does not make the model immune to outliers or high-leverage feature values. Tune *delta* using validation data rather than treating it as a probability.

Both callbacks validate matching, nonempty 1-D inputs and compute float64 residuals without mutating caller data. Nonfinite inputs, residual overflow, and nonrepresentable metric losses raise `ValueError`. The metric uses SciPy's [Huber function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.huber.html) and divides before summing to avoid overflowing a representable mean.

Dataset sample weights are not applied automatically. See the [LightGBM and XGBoost tutorial](../tutorials/huber_loss.ipynb) for examples with contaminated training targets.
