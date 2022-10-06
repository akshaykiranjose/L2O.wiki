# implementation

Despite all the above, the implementations takes quite a novel route.

This figure in the paper does a good job of lending credence to the idea of how a picture is worth a thousand words. 

<img src = "https://github.com/akshaykiranjose/L2O/blob/master/figures/l20%20comp%20graph.JPG", height = "200", width = "350">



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


# How are these functions used in code?

Classes other than the optimizer in code are 
1. the quadratic function $f(\theta) = || W \theta - y ||_2^2$ is abstracted as an object like below

```python
class Quadratic():
    
    def __init__(self, random_seed, **kwargs):
        npr.seed(random_seed)
        self.W= npr.normal(loc = 0.0, scale = 1e0, size=(10,10))
        self.y = npr.normal(loc = 0.0, scale = 1e0, size=(10,1))
        
        self.theta = np.linalg.inv(self.W) @ self.y 
        # calculated value of theta that minimizes loss
        # reutrned value must be very close, element-wise
        
    def __call__(self, theta):
        return np.mean(np.sum((self.W @ theta - self.y)**2, axis=1))
    
    def grad(self, theta):
        return grad(self.__call__)(theta)
```
2. the below is needed for tensorflow to be able to find the find gradients of the loss and backpropogate to nudge the parameters.
   be mindful that this is a tensorflow requirement.

```python

class QuadraticLoss(Loss):
    
    def __init__(self, random_seed):
        super().__init__()
        npr.seed(random_seed)
        self.W= npr.normal(loc = 0.0, scale = 1e0, size=(10,10))
        self.y = npr.normal(loc = 0.0, scale = 1e0, size=(10,1))
        
    def call(self, theta, required = None):
        return tf.math.reduce_mean(tf.math.reduce_sum((self.W@theta-self.y)**2, axis=1))

```

Pro-Tip: Keep the random seed known for reproducibility of results.