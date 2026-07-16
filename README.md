Iris Species Classification with K-Nearest Neighbors
A small machine learning project where I built a K-Nearest Neighbors (KNN) classifier to identify Iris flower species from their measurements — and along the way, visualized exactly how the algorithm "sees" the data.
About the Project
The Iris dataset is one of the most well-known datasets in machine learning, and I wanted to use it to really get comfortable with KNN from the ground up. It contains 150 flower samples split evenly across three species — Setosa, Versicolor, and Virginica — with four measurements for each: sepal length, sepal width, petal length, and petal width.
The goal was simple: given a flower's measurements, predict which species it belongs to.

What I Did:
Loaded the data using scikit-learn's built-in load_iris() function — no external downloads needed.
Split the data into training and testing sets (70/30) with train_test_split, so the model could be evaluated on data it hadn't seen before.
Scaled the features with StandardScaler. This matters a lot for KNN specifically, since it's a distance-based algorithm — without scaling, features with larger numeric ranges would unfairly dominate the distance calculations.
Trained the classifier using KNeighborsClassifier, testing out several values of K to see how the choice affects performance.
Evaluated the models with accuracy scores and confusion matrices, which helped me get a feel for the classic bias-variance trade-off — too small a K overfits, too large a K underfits.
Visualized the decision boundaries by plotting the first two features on a 2D mesh grid and coloring each region by predicted class. It's a genuinely satisfying way to see how KNN carves up the feature space based on proximity to labeled points.

Why This Was Useful?
This project was less about building something novel and more about building intuition. Working through data preprocessing, tuning a hyperparameter, and visualizing the result end-to-end gave me a much better feel for how a "simple" algorithm like KNN actually behaves in practice — and why steps like feature scaling aren't just boilerplate, they genuinely change your results.

Tech Stack:
Python
scikit-learn
NumPy
Matplotlib
