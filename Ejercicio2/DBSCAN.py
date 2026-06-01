import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Crear carpeta de resultados
os.makedirs("Resultados", exist_ok=True)

# Datos de clientes
clientes = np.array([
    [15, 40],
    [16, 42],
    [15, 38],
    [70, 200],
    [72, 210],
    [71, 190],
    [80, 400],
    [85, 420],
    [90, 450],
    [20, 45],
    [21, 47],
    [19, 44]
])

# Estandarizar datos
scaler = StandardScaler()
clientes_scaled = scaler.fit_transform(clientes)

# Aplicar DBSCAN
dbscan = DBSCAN(
    eps=0.5,
    min_samples=2
)

clusters = dbscan.fit_predict(clientes_scaled)

# Graficar resultados
plt.figure(figsize=(8, 5))

plt.scatter(
    clientes[:, 0],
    clientes[:, 1],
    c=clusters,
    cmap='plasma',
    edgecolor='k',
    s=100
)

plt.xlabel("Ingresos Mensuales (miles de dólares)")
plt.ylabel("Gasto Anual (miles de dólares)")
plt.title("Segmentación de Clientes con DBSCAN")

plt.tight_layout()
plt.savefig("Resultados/segmentacion_dbscan.png", dpi=300)
plt.show()