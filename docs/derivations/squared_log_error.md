## Squared Log Error (RMSLE)

Squared Log Error compares predictions and targets on the natural-logarithmic `log1p` scale. It is useful for nonnegative targets whose relative differences matter more than absolute differences. Zero labels are supported, unlike Squared Percentage Error.

Following the [XGBoost custom-objective tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/custom_metric_obj.html), `SLELoss` uses half the per-sample squared log error:

<img src="https://latex.codecogs.com/svg.latex?d&space;=&space;\log(1&plus;\hat{y})&space;-&space;\log(1&plus;y),&space;\qquad&space;L_{SLE}&space;=&space;\frac{1}{2}d^2" title="d = log(1 + prediction) - log(1 + target), L_SLE = d^2 / 2" />

Differentiating with respect to the prediction on the original target scale gives:

<img src="https://latex.codecogs.com/svg.latex?G_{SLE}&space;=&space;\frac{d}{1&plus;\hat{y}},&space;\qquad&space;H_{SLE}&space;=&space;\frac{1-d}{(1&plus;\hat{y})^2}" title="G_SLE = d / (1 + prediction), H_SLE = (1 - d) / (1 + prediction)^2" />

The Hessian becomes negative when the log difference exceeds 1, so this loss is not globally convex in the original-scale prediction. The objective returns the exact Hessian unchanged; it does not floor negative values. Boosting libraries may reject, ignore, or clip nonpositive curvature, so large overpredictions can make training difficult. Small learning rates, suitable initial predictions, and `max_delta_step` can help. The callbacks are not a log-link model.

### Metric

`RMSLEMetric` returns the square root of the mean **unhalved** squared log error:

<img src="https://latex.codecogs.com/svg.latex?RMSLE&space;=&space;\sqrt{\frac{1}{N}\sum_{i=1}^{N}d_i^2}" title="RMSLE = sqrt(mean(d_i^2))" />

This is neither RMSPE nor RMSE on the original target scale. Minimising the mean SLE and minimising RMSLE have the same ordering, but their values differ. When the conditional log moment exists, the unconstrained population optimum is `expm1(E[log1p(Y) | X])`, not generally the conditional arithmetic mean.

### Domain and numerical handling

- Both callbacks require finite, nonnegative labels and matching, nonempty 1-D arrays.
- Predictions must be finite. Values below `-1 + 1e-6`, including exactly `-1`, are floored there in a new array before evaluating either callback. Caller arrays are never modified.
- Negative predictions above the floor keep their negative `log1p` values. This extends the usual nonnegative-prediction RMSLE for use during boosting; it is not clipping predictions to zero.
- Objective derivatives are evaluated **at** the guarded prediction, not through the clipping operation. Below the floor, these are recovery gradients rather than derivatives of a flat, clipped composite function.
- Float64 arithmetic, `log1p`, and inverse-denominator multiplication keep float32 inputs, zero labels, and very large finite values well behaved.
- Dataset sample weights are not applied automatically.

On nonnegative predictions, the metric agrees with scikit-learn's RMSLE. For nonnegative deployment outputs you can explicitly clip predictions to zero, but evaluate those postprocessed outputs separately, as their score can differ from the training metric.

Use the [LightGBM and XGBoost tutorial](../tutorials/squared_log_error.ipynb) for examples. Models return original-scale predictions: do not apply `expm1` to them.
