import os
from sklearn import datasets
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Crear carpeta de resultados
os.makedirs("Resultados", exist_ok=True)

# Cargar dataset Iris
iris = datasets.load_iris()

X = iris.data
y = iris.target

# Aplicar K-Means
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

y_kmeans = kmeans.fit_predict(X)

# Visualizar clusters
plt.figure(figsize=(8, 5))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y_kmeans,
    cmap='viridis',
    edgecolor='k',
    s=50
)

plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c='red',
    marker='X',
    label='Centroides'
)

plt.xlabel("Largo del sépalo")
plt.ylabel("Ancho del sépalo")
plt.title("Clustering con K-Means en Iris")
plt.legend()

plt.tight_layout()
plt.savefig("Resultados/clustering_kmeans_iris.png", dpi=300)
plt.show()