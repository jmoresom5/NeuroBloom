import numpy as np
import matplotlib.pyplot as plt


def load_planar_dataset():
    """
    Generates a flower-shaped planar dataset.
    Returns:
        X -- input features of shape (2, m)
        Y -- labels (0 or 1) of shape (1, m)
    """
    np.random.seed(1)
    m= 400
    N = int(m / 2)  # number of points per class
    D = 2  # dimensionality
    X = np.zeros((m, D))
    Y = np.zeros((m, 1), dtype='uint8')
    a = 4  # maximum radius
    for j in range(2):
        ix = range(N * j, N * (j + 1))
        t = np.linspace(j * 3.12, (j + 1) * 3.12, N) + np.random.randn(N) * 0.2  # theta
        r = a * np.sin(4 * t) + np.random.randn(N) * 0.2  # radius
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        Y[ix] = j
    # Transpose to match (features, examples) shape
    return X.T, Y.T


def plot_decision_boundary(model, X, Y):
    """
    Plots the decision boundary of a model on a 2D dataset.

    Arguments:
        model -- a function that takes input data and outputs predictions
        X -- input features, shape (2, number of examples)
        Y -- labels, shape (1, number of examples)
    """
    # Set min and max values and add some padding
    x_min, x_max = X[0, :].min() - 1, X[0, :].max() + 1
    y_min, y_max = X[1, :].min() - 1, X[1, :].max() + 1

    # Generate a grid of points with distance h
    h = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # Predict function value for the whole grid
    Z = model(np.c_[xx.ravel(), yy.ravel()].T)
    Z = Z.reshape(xx.shape)

    # Plot contour and training examples
    #RdBu for red-blue
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdBu, alpha=0.6)
    plt.scatter(X[0, :], X[1, :], c=Y.flatten(), cmap=plt.cm.RdBu)
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.show()
