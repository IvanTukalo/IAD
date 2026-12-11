import os
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn import model_selection

from utilities import visualize_classifier

# Вхідний файл, що містить дані (400 записів, 4 класи)
input_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_multivar_nb.txt')

# Завантаження даних із вхідного файлу
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Створення та тренування гаусівського наївного байєсівського класифікатора
classifier = GaussianNB()
classifier.fit(X, y)

# Прогнозування значень для тренувальних даних
y_pred = classifier.predict(X)

# Обчислення якості класифікатора та візуалізація результатів
accuracy = 100.0 * (y == y_pred).sum() / X.shape[0]
print("Accuracy of Naive Bayes classifier =", round(accuracy, 2), "%")
visualize_classifier(classifier, X, y, title="Naive Bayes Classifier (Full Dataset)")

# Розбиття даних на навчальний (80%) і тестовий (20%) набори
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.2, random_state=3
)
classifier_new = GaussianNB()
classifier_new.fit(X_train, y_train)
y_test_pred = classifier_new.predict(X_test)

# Обчислення якості нового класифікатора та візуалізація на тестовій вибірці
accuracy = 100.0 * (y_test == y_test_pred).sum() / X_test.shape[0]
print("Accuracy of the new classifier =", round(accuracy, 2), "%")
visualize_classifier(classifier_new, X_test, y_test, title="Naive Bayes Classifier (Test Set 20%)")

# Потрійна перехресна перевірка (3-fold Cross-Validation)
num_folds = 3
accuracy_values = model_selection.cross_val_score(
    classifier, X, y, scoring='accuracy', cv=num_folds
)
print("Accuracy: " + str(round(100 * accuracy_values.mean(), 2)) + "%")

precision_values = model_selection.cross_val_score(
    classifier, X, y, scoring='precision_weighted', cv=num_folds
)
print("Precision: " + str(round(100 * precision_values.mean(), 2)) + "%")

recall_values = model_selection.cross_val_score(
    classifier, X, y, scoring='recall_weighted', cv=num_folds
)
print("Recall: " + str(round(100 * recall_values.mean(), 2)) + "%")

f1_values = model_selection.cross_val_score(
    classifier, X, y, scoring='f1_weighted', cv=num_folds
)
print("F1: " + str(round(100 * f1_values.mean(), 2)) + "%")
