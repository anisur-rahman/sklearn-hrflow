# A single artificial neuron: the basic building block of neural networks
# and deep learning.
#
# A neuron does two things:
#   1. Weighted sum:  x1 * w1 + x2 * w2 + bias
#   2. Activation:    pass the sum through a function (here ReLU)
#
# The weighted sum is the same formula Linear Regression uses
# (weights = coef_, bias = intercept_). The activation function is what lets
# neural networks learn curves and complex patterns, not just straight lines.
# Here the weights are chosen by hand; in a real network they are learned
# from data during training, like fit() learns coef_.


# ReLU (Rectified Linear Unit) activation function.
# Keeps positive values and turns negative values into 0:
# relu(70) -> 70, relu(0) -> 0, relu(-15) -> 0
def relu(value):
    return max(0, value)


# One neuron with two inputs.
# x1, x2: the input values (e.g. two facts about an employee)
# w1, w2: weights — how much each input matters (bigger = more influence)
# bias:   a constant added at the end that shifts the result up or down
def artificial_neuron(x1, x2, w1, w2, bias):

    # Step 1: Weighted sum — multiply each input by its weight, add the bias.
    weighted_sum = (x1 * w1) + (x2 * w2) + bias

    # Step 2: Activation — apply ReLU to the weighted sum.
    output = relu(weighted_sum)

    return output


# Weighted sum: (20 * 2) + (5 * 4) + 10 = 40 + 20 + 10 = 70
# ReLU: 70 is positive, so it stays 70.
# Try w1=-2: (-40) + 20 + 10 = -10, and ReLU turns it into 0.
result = artificial_neuron(x1=20, x2=5, w1=2, w2=4, bias=10)

# Output: Neuron output: 70
print("Neuron output:", result)
