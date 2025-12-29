import math

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + math.exp(-x))

# Input values
x1 = 0.05
x2 = 0.10

# Weights for hidden layer
w1 = 0.15
w2 = 0.20
w3 = 0.25
w4 = 0.30

# Bias for hidden layer
b1 = 0.35

# Weights for output layer
w5 = 0.40
w6 = 0.45

# Bias for output layer
b2 = 0.60

# ----------------------------
# Forward Propagation
# ----------------------------

# Hidden layer calculations
h1_input = (x1 * w1) + (x2 * w2) + b1
h1_output = sigmoid(h1_input)

h2_input = (x1 * w3) + (x2 * w4) + b1
h2_output = sigmoid(h2_input)

# Output layer calculation
o1_input = (h1_output * w5) + (h2_output * w6) + b2
final_output = sigmoid(o1_input)

# Display results
print("Hidden neuron h1 output:", h1_output)
print("Hidden neuron h2 output:", h2_output)
print("Final output:", final_output)
