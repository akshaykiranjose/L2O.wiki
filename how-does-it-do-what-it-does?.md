## But How?

Think of any optimizer you use in learning frameworks or general mathematical optimization as a black-box that takes in a quantity, (usually the gradient) and churns out a direction for you to nudge the optimization variables along, in the loss landscape; usually to get a better value of loss.

Now there are a plethora of optimization techniques that guarantee convergence in a finite steps using fancy and convoluted math. Then there are heuristics like this learned optimizer, that somehow performs gradient descent which is not made to do so but rather learns to do so. 

*  take in the gradient
*  update the internal states
* use the internal states in conjunction with the input gradient and give an update direction
*  in the hope that it works, repeat.

These, as a matter of fact is what an RNNCell does, generally speaking; so does the LSTMCell and GRUCell.

## Take a look for yourselves

<img src="https://github.com/akshaykiranjose/L2O/blob/master/figures/rnn_step_forward.png" width="600" height="300" />


## Architecture of the model

In tensorflow 2.9 

```python

class LSTMOpt(Model):
    
    """
    The optimizer defined here matches the one in the paper to the best of my interpretation.
    """
    
    def __init__(self, **kwargs):
        
        super(LSTMOpt, self).__init__(**kwargs)
        self.lstm1 = LSTM(20, 
                          return_state=True, 
                          return_sequences=True)
        
        self.lstm2 = LSTM(20, 
                          return_state=True)
        
        self.dense1 = Dense(1, 
                            name='1 dimensional update')
    
        
    def call(self, gradients, states):
        
        if states == None:
            h1,c1,h2,c2 = tf.zeros([10,20]), tf.zeros([10,20]), tf.zeros([10,20]), tf.zeros([10,20])
        else:
            h1,c1,h2,c2 = states
            
        if gradients == None:
            gradients = tf.zeros([10,1,1])
        else:
            gradients = tf.reshape(gradients, [10,1,1])
        
        seq, h1, c1 = self.lstm1(gradients, initial_state = [h1, c1])
        seq, h2,c2 = self.lstm2(seq, initial_state = [h2,c2])
        update = self.dense1(seq)
                        
        states = [h1, c1, h2, c2]
                      
        return update, states
    
lstm = LSTMOpt()
```

it does look something like this