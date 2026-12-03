## Expectile Loss

Expectile regression uses asymmetric squared error. Let *r* = *y* - *prediction* and choose a level *tau* strictly between 0 and 1:

<img src="https://latex.codecogs.com/svg.latex?L_{\tau}(r)&space;=&space;w_{\tau}(r)r^2,&space;\qquad&space;w_{\tau}(r)&space;=&space;\begin{cases}\tau,&space;r&space;\geq&space;0\\1-\tau,&space;r&space;&lt;&space;0\end{cases}" title="L_tau(r) = w_tau(r) r^2, with weight tau for r >= 0 and 1 - tau otherwise" />

Levels above 0.5 penalise underprediction more heavily and target upper conditional expectiles. Levels below 0.5 target lower conditional expectiles. At *tau* = 0.5 the loss is half the squared error and its minimiser is the conditional mean.

Differentiating with respect to the prediction, not the residual, gives:

<img src="https://latex.codecogs.com/svg.latex?G_{\tau}&space;=&space;-2w_{\tau}(r)r,&space;\qquad&space;H_{\tau}&space;=&space;2w_{\tau}(r)&space;\quad&space;(r&space;\neq&space;0)" title="G_tau = -2 w_tau(r) r, H_tau = 2 w_tau(r) for nonzero residual" />

The loss is convex and continuously differentiable. At zero residual the gradient is zero, but the second derivative is undefined unless *tau* = 0.5. The objective uses *H* = 2 *tau* at equality, the curvature from the underprediction side. All returned Hessians are positive for valid levels.

The optimum balances weighted residual magnitudes:

<img src="https://latex.codecogs.com/svg.latex?\tau&space;\sum_{y_i&space;\geq&space;m}(y_i-m)&space;=&space;(1-\tau)&space;\sum_{y_i&space;&lt;&space;m}(m-y_i)" title="tau sum of positive residuals = (1 - tau) sum of negative residual magnitudes" />

This is not quantile regression: expectiles depend on residual magnitudes, not just their signs, and squared errors remain sensitive to outliers. An upper expectile is not a prediction interval endpoint with guaranteed coverage.

`ExpectileMetric` is the arithmetic mean of the same per-sample losses, with no square root or additional normalisation. Set the same `tau` in the objective and metric. Neither callback applies dataset sample weights automatically.

See the [LightGBM and XGBoost tutorial](../tutorials/expectile_loss.ipynb).
