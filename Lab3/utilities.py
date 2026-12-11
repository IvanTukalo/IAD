import numpy as np
import matplotlib.pyplot as plt


def visualize_classifier(classifier, X, y, title=None):
    # Define the minimum and maximum values for X and Y
    # that will be used in the mesh grid
    min_x, max_x = X[:, 0].min() - 1.0, X[:, 0].max() + 1.0
    min_y, max_y = X[:, 1].min() - 1.0, X[:, 1].max() + 1.0

    # Adaptive mesh step size: 0.01 for compact ranges (textbook default),
    # 0.1 for wider coordinate ranges to keep plotting fast and sharp
    span = max(max_x - min_x, max_y - min_y)
    mesh_step_size = 0.1 if span > 20 else 0.01

    # Define the mesh grid of X and Y values
    x_vals, y_vals = np.meshgrid(
        np.arange(min_x, max_x, mesh_step_size),
        np.arange(min_y, max_y, mesh_step_size),
    )

    # Run the classifier on the mesh grid
    output = classifier.predict(np.c_[x_vals.ravel(), y_vals.ravel()])

    # Reshape the output array
    output = output.reshape(x_vals.shape)

    # Create a plot
    plt.figure()
    if title:
        plt.title(title)

    # Choose a color scheme for the plot
    plt.pcolormesh(x_vals, y_vals, output, cmap=plt.cm.gray)

    # Overlay the training points on the plot
    plt.scatter(
        X[:, 0], X[:, 1], c=y, s=75, edgecolors='black', linewidth=1, cmap=plt.cm.Paired
    )

    # Specify the boundaries of the plot
    plt.xlim(x_vals.min(), x_vals.max())
    plt.ylim(y_vals.min(), y_vals.max())

    # Specify the ticks on the X and Y axes (adaptive step for readability)
    tick_step_x = 5.0 if (max_x - min_x) > 20 else 1.0
    tick_step_y = 5.0 if (max_y - min_y) > 20 else 1.0
    plt.xticks(np.arange(int(min_x), int(max_x) + 1, tick_step_x))
    plt.yticks(np.arange(int(min_y), int(max_y) + 1, tick_step_y))

    plt.show()
