## Multiclass Weighted Cross Entropy

Multiclass Weighted Cross Entropy applies a weight *alpha_c* to the loss for each sample whose true class is *c*. The weight can be a single nonnegative value or one nonnegative value per class.

For margins *z* and softmax probabilities *p*, the per-sample loss is:

<img src="https://latex.codecogs.com/svg.latex?L_{MWCE}&space;=&space;-\alpha_c&space;\log&space;p_c,&space;\qquad&space;p_k&space;=&space;\frac{e^{z_k}}{\sum_m&space;e^{z_m}}" title="L_{MWCE} = -alpha_c log p_c, p_k = exp(z_k) / sum_m exp(z_m)" />

The softmax derivative is:

<img src="https://latex.codecogs.com/svg.latex?\frac{\partial&space;p_c}{\partial&space;z_j}&space;=&space;p_c(\mathbb{1}[j=c]&space;-&space;p_j)" title="dp_c/dz_j = p_c (1[j=c] - p_j)" />

The chain rule gives the Gradient with respect to each margin:

<img src="https://latex.codecogs.com/svg.latex?G_j&space;=&space;\frac{\partial&space;L_{MWCE}}{\partial&space;z_j}&space;=&space;\alpha_c(p_j&space;-&space;\mathbb{1}[j=c])" title="G_j = alpha_c (p_j - 1[j=c])" />

The full Hessian contains off-diagonal terms. The objective returns only its diagonal, as required by LightGBM and XGBoost:

<img src="https://latex.codecogs.com/svg.latex?H_{jk}&space;=&space;\alpha_c&space;p_j(\mathbb{1}[j=k]&space;-&space;p_k),&space;\qquad&space;H_{jj}&space;=&space;\alpha_c&space;p_j(1&space;-&space;p_j)" title="H_jk = alpha_c p_j (1[j=k] - p_k), H_jj = alpha_c p_j (1 - p_j)" />

For nonnegative weights the loss is convex and the diagonal Hessian is nonnegative. These are the exact diagonal derivatives, not the scaled diagonal approximation used by the libraries' built-in multiclass objectives. Identical training parameters therefore need not produce identical trees.

With *alpha* = 1 this is regular softmax Cross Entropy. It is also [Multiclass Focal Loss](multiclass_focal.md) with *gamma* = 0.

The evaluation metric is the arithmetic mean of the per-sample weighted losses, divided by the number of samples, not by the sum of weights. The weight belongs to the true class and scales all margin derivatives for that sample. Dataset sample weights are not applied automatically.

The implementation uses float64 margins and log-softmax to keep the metric finite even for very large, confidently incorrect margins. See the [tutorial](../tutorials/multiclass_weighted_cross_entropy.ipynb) for examples using both libraries.
