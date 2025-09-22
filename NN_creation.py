import numpy as np
import copy


def layer_sizes(X, Y):
    """
    This functions creates the size of NN layer with the input of:
       X -- input dataset of shape (input size, number of examples)
       Y -- labels of shape (output size, number of examples)
       and returns:
       n_x -- the size of the input layer
       n_h -- the size of the hidden layer
       n_y -- the size of the output layer
       """
    n_x = X.shape[0]
    n_h = 4
    n_y = Y.shape[0]

    return n_x, n_h, n_y


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def initialize_parameters(n_x, n_h, n_y):
    """
    with inputs n_x, n_h and n_y of the N.N, the weight matrix and bias vectors
    for each layer are created
    """
    #np.random.seed(2)
    W1 = np.random.randn(n_h, n_x) * 0.01
    b1 = np.zeros((n_h, 1))
    W2 = np.random.randn(n_y, n_h) * 0.01
    b2 = np.zeros((n_y, 1))

    parameters = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}

    return parameters


def forward_propagation(X, parameters):
    """
    this function computes forward propagation implementation with W1, b1, W2 and b2, in order
    to compute Z1, A1, Z2 and A2. "Cache" will store the current values
     of Z1,A1,Z2 and A2, given as an input to the backpropagation function
    """
    W1 = parameters["W1"]
    b1 = parameters["b1"]
    W2 = parameters["W2"]
    b2 = parameters["b2"]

    Z1 = np.dot(W1, X) + b1
    A1 = np.tanh(Z1)  # activation function used for hidden layer
    Z2 = np.dot(W2, A1) + b2
    A2 = sigmoid(Z2)  # activation function used for output layer

    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2}
    return A2, cache


def compute_cost(A2, Y):
    """
    this function computes de cost function J with A2, which contains the all prediction on
    all the examples in the training set. The cost function used is Binary Cross-Entropy.
    A2 -- sigmoid output of the second activation(1, m)
    Y -- "true" labels vector of shape (1, m)
    """
    m = Y.shape[1] #number of examples
    cost = -(1 / m) * np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))
    cost = float(np.squeeze(cost))  # remove the axis with the Singleton element
    return cost


def backward_propagation(parameters, cache, X, Y):
    """
    this function computes backward propagation implementation with the inputs dictionaries
    "parameters (W1,b1,W2,b2)" and "cache (Z1,A1,Z2,A2)", X and Y as input data of shape (2,m)
    and "true" labels vector (1, m). The function returns the derivated parameters and stored in "Grads"
    """
    m = X.shape[1] #number of input data
    W2 = parameters["W2"]
    A1, A2 = cache["A1"], cache["A2"]

    dZ2 = A2 - Y
    dW2 = np.dot(dZ2, A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dZ1 = np.dot(W2.T, dZ2) * (1 - np.power(A1, 2))
    dW1 = np.dot(dZ1, X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    grads = {"dW1": dW1, "db1": db1,
             "dW2": dW2, "db2": db2}
    return grads


def update_parameters(parameters, grads, learning_rate=1.2):
    """
    Updates "parameters" dictionary of (W1,b1,W2,b2) with "grads" (dW1,db1,dW2,db2),
    using the gradient descent update rule with a learning rate of 1.2.
    copy.deepcopy() avoids input parameters being modified within the function.
    """
    W1 = copy.deepcopy(parameters["W1"])
    b1 = copy.deepcopy(parameters["b1"])
    W2 = copy.deepcopy(parameters["W2"])
    b2 = copy.deepcopy(parameters["b2"])

    dW1 = copy.deepcopy(grads["dW1"])
    db1 = copy.deepcopy(grads["db1"])
    dW2 = copy.deepcopy(grads["dW2"])
    db2 = copy.deepcopy(grads["db2"])

    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1
    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2

    parameters = {"W1": W1,
                  "b1": b1,
                  "W2": W2,
                  "b2": b2}

    return parameters


def nn_model(X, Y, n_h, num_iterations=10000, print_cost=False):
    # --------------parameters initialization--------------
    np.random.seed(3)
    n_x = layer_sizes(X, Y)[0]  # size of the input layer
    n_y = layer_sizes(X, Y)[2]  # size of the output layer

    parameters = initialize_parameters(n_x, n_h, n_y)

    # --------------N.N. training --------------
    for i in range(0, num_iterations):
        A2, cache = forward_propagation(X, parameters)
        cost = compute_cost(A2, Y)
        grads = backward_propagation(parameters, cache, X, Y)
        parameters = update_parameters(parameters, grads)
        if print_cost and i % 1000 == 0:
            print(f"iteration {i}, cost: {cost:.4f}")
    return parameters


def model_prediction(parameters, X):
    """
    this function computes probabilities using forward propagation,
    and classifies to 0/1 using 0.5 as the threshold.
    """
    A2, cache = forward_propagation(X, parameters)
    predictions = (A2 > 0.5)
    return predictions
