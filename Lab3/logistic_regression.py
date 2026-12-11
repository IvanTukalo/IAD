import numpy as np
from sklearn import linear_model

from utilities import visualize_classifier

# Варіант 4 вхідних даних (12 двовимірних точок, 4 класи: 0, 1, 2, 3)
X = np.array([
    [18, 22], [14, 28], [14, 22],
    [62, 30], [61, 26], [59, 26],
    [23, 59], [23, 53], [22, 65],
    [56, 61], [58, 67], [55, 64]
], dtype=float)
y = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])

# Створення та тренування логістичного класифікатора
classifier = linear_model.LogisticRegression(solver='lbfgs', max_iter=1000)
classifier.fit(X, y)

# Перевірка точності класифікації на навчальній вибірці
y_pred = classifier.predict(X)
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Variant 4 - Logistic Regression")
print("True labels:     ", y)
print("Predicted labels:", y_pred)
print("Accuracy of Logistic Regression classifier =", round(accuracy, 2), "%")
print("Iterations to converge:", classifier.n_iter_[0])

# Візуалізація роботи класифікатора
visualize_classifier(classifier, X, y, title="Logistic Regression Classifier (Variant 4)")
