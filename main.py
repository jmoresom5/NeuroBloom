import numpy as np
from NN_creation import nn_model, model_prediction
from planar_utils import plot_decision_boundary, load_planar_dataset
import matplotlib.pyplot as plt

# 1)----Load the Dataset----.
X, Y = load_planar_dataset()

# 2)----Visualize the data----.
plt.scatter(X[0, :], X[1, :], c=Y, s=40, cmap=plt.cm.RdBu)
plt.title("Input data distribution")
plt.show()
plt.close()


shape_X = X.shape
shape_Y = Y.shape
m = 400  # training examples
print('The shape of X is: ' + str(shape_X))
print('The shape of Y is: ' + str(shape_Y))
print('I have m = %d training examples!' % (m))
# n_h: size of the hidden layer

# 4) ----Train the model and get parameters----
parameters = nn_model(X, Y, n_h=4, num_iterations=10000, print_cost=True)

# 6)----Plot the decision boundary----
plt.title("Decision Boundary for hidden layer size " + str(4))
plot_decision_boundary(lambda x: model_prediction(parameters, x), X, Y)
plt.show()

# Print accuracy
predictions = model_prediction(parameters, X)
accuracy = ((np.dot(Y, predictions.T) + np.dot(1 - Y, 1 - predictions.T)) / Y.size * 100).item()

print(f"Dataset accuracy: {accuracy:.2f}%")
