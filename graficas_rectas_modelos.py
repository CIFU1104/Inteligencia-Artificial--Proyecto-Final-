import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

# ==============================
# 1. Cargar el dataset original
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "train.csv")  # aquí asumo que estás DENTRO de amazon_review_sa_binary_csv

print("Usando CSV:", csv_path)
df = pd.read_csv(csv_path, encoding="latin-1")

# Normalizar columnas como en tu proyecto
if "class_index" in df.columns:
    df = df.rename(columns={
        "class_index": "label",
        "review_title": "title",
        "review_text": "text"
    })

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")
df["review"] = (df["title"] + " " + df["text"]).str.lower()
df["label"] = df["label"].map({1: 0, 2: 1})  # 0 = negativo, 1 = positivo

# ==============================
# 2. Tomar una muestra pequeña
# ==============================
N_SAMPLES = 1000  # para que no se demore
if len(df) > N_SAMPLES:
    df = df.sample(n=N_SAMPLES, random_state=42)

X = df["review"].values
y = df["label"].values

# ==============================
# 3. Train / Test split (mismo dataset, solo para mostrar)
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==============================
# 4. TF-IDF (ligero)
# ==============================
vectorizer = TfidfVectorizer(
    max_features=1000,   # bajito para que sea rápido
    ngram_range=(1, 2),
    min_df=5
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ==============================
# 5. PCA a 2D
# ==============================
pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_vec.toarray())
X_test_2d  = pca.transform(X_test_vec.toarray())

# Solo vamos a graficar y entrenar con TRAIN (como en la imagen ejemplo)
X2 = X_train_2d
y2 = y_train

# Rango para la malla de la frontera
# Rango ajustado automáticamente a tus datos en PCA
x_min, x_max = X2[:, 0].min(), X2[:, 0].max()
y_min, y_max = X2[:, 1].min(), X2[:, 1].max()

# Añade un pequeño margen (muy pequeño)
margin_x = (x_max - x_min) * 0.05
margin_y = (y_max - y_min) * 0.05

x_min -= margin_x
x_max += margin_x
y_min -= margin_y
y_max += margin_y

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300)
)
grid_points = np.c_[xx.ravel(), yy.ravel()]

# ==============================
# 6. SVM en el espacio 2D + recta
# ==============================
svm_2d = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
svm_2d.fit(X2, y2)

Z_svm = svm_2d.decision_function(grid_points)
Z_svm = Z_svm.reshape(xx.shape)

plt.figure(figsize=(8, 6))
# puntos coloreados por clase (0 = rojo, 1 = azul)
plt.scatter(X2[y2 == 0, 0], X2[y2 == 0, 1], c="red", s=15, alpha=0.5, label="Clase 0 (negativo)")
plt.scatter(X2[y2 == 1, 0], X2[y2 == 1, 1], c="blue", s=15, alpha=0.5, label="Clase 1 (positivo)")

# frontera de decisión del SVM (línea donde decision_function = 0)
plt.contour(xx, yy, Z_svm, levels=[0], colors="black", linewidths=2)

plt.title("Proyección 2D + frontera de decisión (SVM)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("frontera_svm_2d.png")
plt.show()

# ==============================
# 7. MLP en el espacio 2D + frontera
# ==============================
mlp_2d = MLPClassifier(
    hidden_layer_sizes=(32,),  # chiquita para que entrene rápido
    activation="relu",
    solver="adam",
    alpha=1e-3,
    max_iter=200,
    random_state=42
)
mlp_2d.fit(X2, y2)

# Para MLP usamos probabilidad para trazar la línea p=0.5
probs = mlp_2d.predict_proba(grid_points)[:, 1]
Z_mlp = probs.reshape(xx.shape)

plt.figure(figsize=(8, 6))
plt.scatter(X2[y2 == 0, 0], X2[y2 == 0, 1], c="red", s=15, alpha=0.5, label="Clase 0 (negativo)")
plt.scatter(X2[y2 == 1, 0], X2[y2 == 1, 1], c="blue", s=15, alpha=0.5, label="Clase 1 (positivo)")

# frontera de decisión del MLP (probabilidad = 0.5)
plt.contour(xx, yy, Z_mlp, levels=[0.5], colors="green", linewidths=2)

plt.title("Proyección 2D + frontera de decisión (MLP)")
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("frontera_mlp_2d.png")
plt.show()

print("Se generaron las figuras 'frontera_svm_2d.png' y 'frontera_mlp_2d.png'")
