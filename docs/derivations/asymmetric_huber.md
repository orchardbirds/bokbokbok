## Asymmetric Huber Loss

Asymmetric Huber loss combines Huber's bounded gradient with expectile-style asymmetric weights. For error *e* = *prediction* - *target*, a finite threshold *delta* > 0, and a finite level *tau* strictly between 0 and 1, let *H* be ordinary [Huber loss](huber.md). The definition is:

<img src="https://latex.codecogs.com/svg.latex?L_{\tau,\delta}(e)&space;=&space;2w_\tau(e)H_\delta(e),&space;\qquad&space;w_\tau(e)&space;=&space;\begin{cases}\tau,&space;e&space;\leq&space;0\\1-\tau,&space;e&space;&gt;&space;0\end{cases}" title="L(e) = 2 w(e) H_delta(e), w(e) = tau for e <= 0 and 1 - tau for e > 0" />

Negative *e* is underprediction. Larger *tau* penalises underprediction more heavily and moves fitted values upwards. The factor 2 makes *tau* = 0.5 **exactly ordinary Huber loss**, not half Huber. Neither LightGBM nor XGBoost provides this objective natively.

The Gradient and Hessian with respect to the prediction are:

<img src="https://latex.codecogs.com/svg.latex?G(e)&space;=&space;2w_\tau(e)\,\mathrm{clip}(e,-\delta,\delta),&space;\qquad&space;H(e)&space;=&space;2w_\tau(e)\,\mathbf{1}\{|e|&space;\leq&space;\delta\}" title="G(e) = 2 w(e) clip(e, -delta, delta), H(e) = 2 w(e) 1{abs(e) <= delta}" />

The Gradient is continuous, including at zero, so the loss is convex and continuously differentiable. The second derivative is undefined at ±*delta*, and at zero unless *tau* = 0.5. The callback uses the quadratic-side curvature at ±*delta* and the underprediction-side curvature at zero, matching `HuberLoss` and `ExpectileLoss`.

### Curvature floor

As with `HuberLoss`, the true curvature is zero in the tails, which can stall Newton-style tree learning when errors start far from the target. `hessian_floor` is applied to the ordinary Huber curvature **before** the asymmetric weight. The default 1.0 therefore supplies weighted unit surrogate curvature, `2 * w(e)`, everywhere. `hessian_floor=0` gives the analytic curvature away from the kinks. The floor changes only the curvature given to the tree learner, never the gradient, loss, or metric.

### Relationship to expectiles and quantiles

Inside the quadratic region, the loss equals [Expectile loss](expectile.md) at the same *tau*; as *delta* grows, a minimiser approaches the *tau*-expectile. As *delta* shrinks, the loss divided by 2 *delta* approaches [pinball loss](quantile.md), so a minimiser approaches the *tau*-quantile. For finite *delta*, a minimiser is generally **neither** a specified expectile nor a specified quantile. It solves the balance condition below, which bounds the influence of each error:

<img src="https://latex.codecogs.com/svg.latex?\tau\,\mathbb{E}\left[\mathrm{clip}(e,-\delta,\delta);\,e\leq&space;0\right]&space;&plus;&space;(1-\tau)\,\mathbb{E}\left[\mathrm{clip}(e,-\delta,\delta);\,e&gt;0\right]&space;=&space;0" title="tau E[clip(e); e <= 0] + (1 - tau) E[clip(e); e > 0] = 0" />

Use *tau* to express asymmetric costs and *delta*, in target units, to set where errors stop growing quadratically. Tune both on representative validation data. Bounded gradients reduce the influence of target outliers, but not of every form of contamination, such as high-leverage feature values.

### LightGBM split heuristics

LightGBM estimates the row count in each histogram bin from Hessians: `round(hessian * num_data / sum_hessian)`. With asymmetric curvature, rows with small weights count as fewer rows, and a sparsely populated bin can round to zero. This changes how `min_data_in_leaf` constrains splits, so the chosen thresholds can differ from those with unit curvature. With many rows per bin the effect is usually small. If *tau* is far from 0.5, consider tuning `min_data_in_leaf` and `min_sum_hessian_in_leaf`. XGBoost constrains leaves by Hessian sums through `min_child_weight`, which is scaled by the same weights.

### Stable evaluation and metric

`AsymmetricHuberMetric(tau=0.5, delta=1.0)` reports the arithmetic mean of the same loss, without a square root or further normalisation. The curvature floor does not affect it. Use the same *tau* and *delta* in the objective and metric.

The metric evaluates tail losses as `2 * w(e) * delta * (abs(e) - delta / 2)`, reordering the products so that a representable weighted loss does not overflow because the unweighted loss would. It divides before summing so a representable mean is not lost to an overflowing sum.

Both callbacks validate matching, nonempty 1-D arrays and finite float64 residuals without mutating caller data. Nonfinite inputs, residual overflow, and nonrepresentable derivatives or per-sample losses raise `ValueError` rather than clipping. Predictions are on the original regression scale. Dataset sample weights are not applied automatically.

See the [LightGBM and XGBoost tutorial](../tutorials/asymmetric_huber_loss.ipynb).
