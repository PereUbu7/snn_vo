# Spiking Neural Networks with Variational Optimization

## test1.cpp
### architecture and data
Here I've hard coded the following reservoir architecture:
![network architecture](NeuralNetworkTestExecutor_graph.svg "Network architecture")
So I'll try to use this highly recurrent snn as a sequence classifier this toy data:
![example 1](Data_example_1.gif "Example 1 (7)")
![example 2](Data_example_2.gif "Example 2 (1)")
This data is transformed into a sequence of two dimensional data points where one dimension siginifies the normalized x-value of the pen, and the other dimension is the y-value. Spike pulses are then sampled with the probability of these values (which are between 0 and 1) and fed into the reservoir through the input neuron synapses.
When receiving the first example, which is a seven (7) being drawn, it should output one class and the other class on recveiving a one (1) being drawn.
### optimizing
Since it would be hard to trace a gradient through time in this recurrent (and pretty chaotic) network and since the gradient would be non-continuous thanks to the spiking nature of snns I'll use variation optimization in order to optimize this problem.
#### parameters
for each Leaky Integrate and Fire Neuron I have 3 learnable parameters:
- Membrane threshold
- Membrane volage decay
- Spike strength
#### variational optimization
say I sample from a distribution $p(x\vert \theta)$ so as to create pertubations on my parameters. This way I can create a population of snns that I can evaluate. Then with some clever math you can show that


$$
\frac{\partial}{\partial \theta} \mathbb{E}_{x\sim p(x\vert \theta)} f(x) =
\mathbb{E}_{x\sim p(x\vert \theta)} f(x) \frac{\partial}{\partial \theta} \log p(x\vert \theta)
$$


This way, evaluating a population of snns sampled from a known distribution, I can approximate the gradient of that very distribution by my snns' loss function. I.e., I can make gradient descent on how I sample my population in order to find an optimal population of snns. The mean (or median) of that population should be my optimal snn as well. Let's try it!
If I sample my population pertubations from the normal distribution:

$$
\mathcal{N}(\mu,\sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}e^{\frac{-(x-\mu)^2}{2\sigma^2}}
$$


I can, from that first formula derive the score-function gradient estimates for $\mu$ and $\sigma$:

$$
\frac{\partial}{\partial\mu}\mathbb{E}[f(x)] = \frac{1}{N}\displaystyle\sum_i f(x)_i\frac{\epsilon_i}{\sigma^2}
$$
$$
\frac{\partial}{\partial\sigma}\mathbb{E}[f(x)] = \frac{1}{N}\displaystyle\sum_i f(x)_i\left(\frac{\epsilon_i^2}{\sigma^3} - \frac{1}{\sigma}\right)
$$

where $N$ is my population size, $\epsilon = x-\mu$ is the sampled parameter's deviation from the mean, and $f(x)$ is its loss. Thus the perturbation must be sampled from $\mathcal{N}(0,\sigma^2)$ and added to $\mu$ once.

If optimizing $\log\sigma$ instead, the sigma score becomes $\epsilon^2/\sigma^2 - 1$; it must not be used as the gradient for a direct update to $\sigma$.

### results
Running this program yields the following terminal output:
```
Starting up...
Time: 684471772 microseconds
Membrane thresholds: {0.825861, 1.25785, 1.43419, 1.4105, 0.991651, 1.93266, 1.01816, 0.383095, 1.7174, 1.21281, 1.66003, 1.25797, 2.04742, 1.83427}
Decay rates: {0.0624681, 0.00989384, 0.114897, 0.0998155, 0.0942955, 0.137901, 0.0673146, 0.170785, 0.0543613, -0.00327414, 0.0946948, 0.116784, 0.108136, 0.0403326}
Spike strengths: {1.73579, 1.06781, 1.01801, 0.956572, 1.53122, 0.352817, 1.8371, 1.28562, 0.603803, 1.78209, 0.140241, 1.74101, 0.846187, -0.0345501}
------------ Test run of mean network ------------
Executing datapoint
Tick
Tick
Tick
0                       Input neuron spiked!
Tick
Tick
0                       Input neuron spiked!
  0                     Output neuron spiked!
Tick
0                       Input neuron spiked!
Tick
0                       Input neuron spiked!
  0                     Output neuron spiked!
Tick
0                       Input neuron spiked!
Tick
0                       Input neuron spiked!
  0                     Output neuron spiked!
Tick
0                       Input neuron spiked!
 1                      Input neuron spiked!
Tick
0                       Input neuron spiked!
  0                     Output neuron spiked!
Tick
0                       Input neuron spiked!
Tick
0                       Input neuron spiked!
  0                     Output neuron spiked!
Tick
 1                      Input neuron spiked!
Tick
0                       Input neuron spiked!
  0                     Output neuron spiked!
Tick
 1                      Input neuron spiked!
Tick
  0                     Output neuron spiked!
Tick
Tick
  0                     Output neuron spiked!
Tick
0                       Input neuron spiked!
Tick
 1                      Input neuron spiked!
  0                     Output neuron spiked!
Executing datapoint
Tick
Tick
Tick
Tick
Tick
Tick
0                       Input neuron spiked!
 1                      Input neuron spiked!
Tick
0                       Input neuron spiked!
Tick
 1                      Input neuron spiked!
  0                     Output neuron spiked!
Tick
```
which means that we are definately fitting this network to the data.
We can also see that we don't get an optimal solution since it only outputs on the zeroth output neuron. The code prints loss and parameters to a file that I've plotted in Octave:
![loss](test1_loss.png "Loss")
![parameters](test1_parameters.png "Parameters")
We can se that the loss is going down and stabilizing, so we've hit a local minimum in the loss landscape. We can also see that the sigmas are pretty spread out and not really going towards zero, which they should if you find a solution that is a good fit, so this archietecture probably can't model this data very effectively.