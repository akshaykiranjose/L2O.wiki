Despite all the above, the implementations takes quite a novel route.

This figure in the paper does a good job of lending credence to the idea of how a picture is worth a thousand words. 

<img src = "https://github.com/akshaykiranjose/L2O/blob/master/figures/l20%20comp%20graph.JPG" >



* let $f(\theta) = || W \theta - y ||_2^2$ be function to be optimized w.r.t $\theta$
* $m$ in the pic is the LSTM Opimizer
* 1. It takes in the gradient $\nabla f$
  2. It updates its cell state $c$ and hidden state $h$ and churns out $g$
  3. $g$ it the update at that instant.
  4. keep $f(\theta + g)$ as the new loss.
find gradient of $f$ at the new location and continue feeding the grad into the LSTM

* Once the above steps have been performed for some steps or 'unrolls' as it is called in the paper, time to update the parameters of the LSTM using the gradients of the sum of losses over all these steps w.r.t the parameters of the LSTM.

That sounds like a handful.
Try reading the paper or going through the implementation to get more insight.