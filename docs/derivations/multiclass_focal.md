## Multiclass Focal Loss

Multiclass Focal Loss applies the scaling parameter *alpha* and the focusing parameter *gamma* to softmax Cross Entropy. Here *alpha* can be a single value or one value per class.

For a sample with true class *c*, margins *z* and softmax probabilities *p*, we take the definition of the Focal Loss from [this paper](https://arxiv.org/pdf/1708.02002.pdf):

<img src="https://latex.codecogs.com/svg.latex?L_{MFL}&space;=&space;-&space;\alpha_{c}(1&space;-&space;p_{c})^{\gamma}&space;\log&space;p_{c},&space;\quad&space;p_{k}&space;=&space;\frac{e^{z_{k}}}{\sum_{m}&space;e^{z_{m}}}" title="L_{MFL} = - \alpha_{c}(1 - p_{c})^{\gamma} \log p_{c}, \quad p_{k} = \frac{e^{z_{k}}}{\sum_{m} e^{z_{m}}}" />

To keep the expressions numerically stable, we write everything in terms of the following quantities. Note that *r* is at most 1, so no negative power of *q* appears:

<img src="https://latex.codecogs.com/svg.latex?\begin{aligned}&space;q&space;&&space;=&space;1&space;-&space;p_{c}&space;=&space;\sum_{j&space;\neq&space;c}&space;p_{j},&space;\quad&space;r_{j}&space;=&space;\frac{p_{j}}{q}&space;\\&space;A&space;&&space;=&space;\gamma&space;p_{c}&space;\log&space;p_{c}&space;-&space;q&space;\\&space;B&space;&&space;=&space;-\gamma(\gamma&space;-&space;1)&space;p_{c}^{2}&space;\log&space;p_{c}&space;&plus;&space;2\gamma&space;q&space;p_{c}&space;&plus;&space;q^{2}&space;\\&space;s_{j}&space;&&space;=&space;\begin{cases}&space;1,&space;&&space;j&space;=&space;c&space;\\&space;-r_{j},&space;&&space;j&space;\neq&space;c&space;\end{cases}&space;\qquad&space;t_{j}&space;=&space;\begin{cases}&space;q&space;-&space;p_{c},&space;&&space;j&space;=&space;c&space;\\&space;r_{j}(2p_{j}&space;-&space;1),&space;&&space;j&space;\neq&space;c&space;\end{cases}&space;\end{aligned}" title="\begin{aligned} q & = 1 - p_{c} = \sum_{j \neq c} p_{j}, \quad r_{j} = \frac{p_{j}}{q} \\ A & = \gamma p_{c} \log p_{c} - q \\ B & = -\gamma(\gamma - 1) p_{c}^{2} \log p_{c} + 2\gamma q p_{c} + q^{2} \\ s_{j} & = \begin{cases} 1, & j = c \\ -r_{j}, & j \neq c \end{cases} \qquad t_{j} = \begin{cases} q - p_{c}, & j = c \\ r_{j}(2p_{j} - 1), & j \neq c \end{cases} \end{aligned}" />

Using the chain rule through the softmax, the Gradient with respect to each margin is:

<img src="https://latex.codecogs.com/svg.latex?G_{j}&space;=&space;\frac{\partial&space;L_{MFL}}{\partial&space;z_{j}}&space;=&space;\alpha_{c}&space;q^{\gamma}&space;A&space;s_{j}" title="G_{j} = \frac{\partial L_{MFL}}{\partial z_{j}} = \alpha_{c} q^{\gamma} A s_{j}" />

Gradient boosting libraries only use the diagonal of the Hessian, which is:

<img src="https://latex.codecogs.com/svg.latex?H_{j}&space;=&space;\frac{\partial^{2}&space;L_{MFL}}{\partial&space;z_{j}^{2}}&space;=&space;\alpha_{c}&space;q^{\gamma}&space;(s_{j}^{2}&space;B&space;&plus;&space;A&space;t_{j})" title="H_{j} = \frac{\partial^{2} L_{MFL}}{\partial z_{j}^{2}} = \alpha_{c} q^{\gamma} (s_{j}^{2} B + A t_{j})" />

By setting *alpha* = 1 and *gamma* = 0 we have *A* = -*q* and *B* = *q*², which gives the Gradient and Hessian of softmax Cross Entropy, as expected:

<img src="https://latex.codecogs.com/svg.latex?G_{j}&space;=&space;p_{j}&space;-&space;\mathbb{1}[j&space;=&space;c],&space;\qquad&space;H_{j}&space;=&space;p_{j}(1&space;-&space;p_{j})" title="G_{j} = p_{j} - \mathbb{1}[j = c], \qquad H_{j} = p_{j}(1 - p_{j})" />

For *gamma* > 0 the loss is not convex, so some Hessian values can be negative. As with the binary Weighted Focal Loss, they are passed to LightGBM / XGBoost exactly.
