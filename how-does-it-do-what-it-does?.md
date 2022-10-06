## But How?

Think of any optimizer you use in learning frameworks or general mathematical optimization as a black-box that takes in a quantity, (usually the gradient) and churns out a direction for you to nudge the optimization variables along in the loss landscape, usually to get a better value of loss.

Now there are a plethora of optimization techniques that guarantee convergence in a finite steps using fancy and convoluted math. Then there are heuristics like this learned optimizer, that somehow performs gradient descent which is not made to do so but rather learns to do so. 

*  take in the gradient
*  update the internal states
* use the internal states in conjunction with the input gradient and give an update direction
*  in the hope that it works, repeat.

These, as a matter of fact is what an RNNCell does, generally speaking; so does the LSTMCell and GRUCell.

## Take a look for yourselves

<img src="https://github.com/akshaykiranjose/L2O/blob/master/figures/rnn_step_forward.png" width="600" height="300" />
