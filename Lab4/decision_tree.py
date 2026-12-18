import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from sklearn import model_selection
from sklearn.tree import DecisionTreeClassifier

from utilities import visualize_classifier

# Завантаження вхідних даних (360 записів, 2 класи)
input_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_decision_trees.txt')
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# Розділення вхідних даних на два класи на основі міток
class_0 = np.array(X[y == 0])
class_1 = np.array(X[y == 1])

# Візуалізація вхідних даних
plt.figure()
plt.scatter(
    class_0[:, 0], class_0[:, 1], s=75,
    color='black', linewidth=1, marker='x'
)
plt.scatter(
    class_1[:, 0], class_1[:, 1], s=75,
    facecolors='white', edgecolors='black', linewidth=1, marker='o'
)
plt.title('Вхідні дані')

# Розбиття даних на навчальний (75%) і тестовий (25%) набори
X_train, X_test, y_train, y_test = model_selection.train_test_split(
    X, y, test_size=0.25, random_state=5
)

# Класифікатор на основі дерева прийняття рішень
params = {'random_state': 0, 'max_depth': 4}
classifier = DecisionTreeClassifier(**params)
classifier.fit(X_train, y_train)
visualize_classifier(classifier, X_train, y_train, 'Training dataset')

# Прогнозування та візуалізація на тестовому наборі даних
y_test_pred = classifier.predict(X_test)
visualize_classifier(classifier, X_test, y_test, 'Test dataset')

# Оцінка роботи класифікатора
class_names = ['Class-0', 'Class-1']
print("\n" + "#" * 40)
print("\nClassifier performance on training dataset\n")
print(classification_report(
    y_train, classifier.predict(X_train), target_names=class_names
))
print("#" * 40 + "\n")

print("#" * 40)
print("\nClassifier performance on test dataset\n")
print(classification_report(
    y_test, y_test_pred, target_names=class_names
))
print("#" * 40 + "\n")

plt.show()
