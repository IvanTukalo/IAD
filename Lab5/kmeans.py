import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn import metrics

# Завантаження вхідних даних (350 двовимірних точок без міток класів)
input_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data_clustering.txt')
X = np.loadtxt(input_file, delimiter=',')

num_clusters = 5

# Візуалізація вхідних даних
plt.figure()
plt.scatter(X[:, 0], X[:, 1], marker='o', facecolors='none', edgecolors='black', s=80)
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
plt.title('Вхідні дані')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())

# Створення та навчання моделі кластеризації K-середніх
kmeans = KMeans(init='k-means++', n_clusters=num_clusters, n_init=10, random_state=42)
kmeans.fit(X)

# Виведення числових результатів кластеризації у термінал
cluster_centers = kmeans.cluster_centers_
silhouette = metrics.silhouette_score(X, kmeans.labels_)
print(f"Dataset shape: {X.shape}")
print(f"Number of clusters: {num_clusters}")
print(f"Iterations to converge: {kmeans.n_iter_}")
print(f"Inertia (SSE): {kmeans.inertia_:.4f}")
print(f"Silhouette score: {silhouette:.4f}")
print("\nCluster centers and sizes:")
for i, center in enumerate(cluster_centers):
    count = int((kmeans.labels_ == i).sum())
    print(f"  Cluster {i}: center = ({center[0]:.4f}, {center[1]:.4f}), points = {count}")

# Визначення кроку та сітки точок для відображення границь кластерів
step_size = 0.01
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
x_vals, y_vals = np.meshgrid(
    np.arange(x_min, x_max, step_size),
    np.arange(y_min, y_max, step_size),
)

# Прогнозування міток кластерів для всіх точок сітки
output = kmeans.predict(np.c_[x_vals.ravel(), y_vals.ravel()])

# Графічне відображення областей кластерів
output = output.reshape(x_vals.shape)
plt.figure()
plt.clf()
plt.imshow(
    output,
    interpolation='nearest',
    extent=(x_vals.min(), x_vals.max(), y_vals.min(), y_vals.max()),
    cmap=plt.cm.Paired,
    aspect='auto',
    origin='lower',
)

# Відображення вхідних точок поверх областей
plt.scatter(X[:, 0], X[:, 1], marker='o', facecolors='none', edgecolors='black', s=80)

# Відображення центрів кластерів (центроїдів)
plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    marker='o',
    s=210,
    linewidths=4,
    edgecolors='black',
    facecolors='black',
    zorder=12,
)

plt.title('Границі кластерів')
plt.xlim(x_min, x_max)
plt.ylim(y_min, y_max)
plt.xticks(())
plt.yticks(())
plt.show()
