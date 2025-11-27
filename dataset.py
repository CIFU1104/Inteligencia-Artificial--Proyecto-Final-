# ============================================================
# Proyecto IIA - Amazon Review Polarity
# Comparación SVM vs Red Neuronal Multicapa (MLP)
# ============================================================
# NOTA: Algunas partes de este código fueron generadas/ajustadas
# con ayuda de una IA generativa (ChatGPT) a partir de prompts
# del autor. El estudiante debe revisar y entender cada sección.
# ============================================================

import os
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

# Carpeta donde está este script (por ejemplo dataset.py o main.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Ruta al CSV relativa al script
csv_path = os.path.join(BASE_DIR, "amazon_review_sa_binary_csv", "train.csv")

# Muestra para no matar el PC (ajustar según recursos)
USE_SUBSAMPLE = True
N_SAMPLES = 500_000   # si tu PC no aguanta, bájalo a 200_000

# Parámetros del split train/test
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Parámetros del TF-IDF
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)   # unigrams + bigrams
MIN_DF = 5
STOP_WORDS = None      # puedes usar "english" si quieres quitar stopwords


print("Usando CSV:", csv_path)

# ============================================================
# 2. CARGA Y PREPROCESAMIENTO DEL DATASET
# ============================================================

# Leer el CSV
df = pd.read_csv(csv_path, encoding="latin-1")  # "latin-1" suele funcionar bien

print("Shape original:", df.shape)
print("Columnas originales:", df.columns)

# Normalizar nombres de columnas al formato deseado
# El README dice: 3 columnas -> class_index, review_title, review_text
if "class_index" in df.columns:
    df = df.rename(columns={
        "class_index": "label",
        "review_title": "title",
        "review_text": "text"
    })

# Asegurar que existan las columnas esperadas
print("\nColumnas después de renombrar:", df.columns)

# Rellenar NaN con cadenas vacías
df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

# Unir título + texto y pasar todo a minúsculas
df["review"] = (df["title"] + " " + df["text"]).str.lower()

# Mapeo de etiquetas:
# En el dataset original:
#  1 -> negativo
#  2 -> positivo
# Usaremos:
#  0 -> negativo, 1 -> positivo
df["label"] = df["label"].map({1: 0, 2: 1})

print("\nEjemplo de datos preprocesados:")
print(df[["label", "review"]].head())

# Submuestreo (opcional)
if USE_SUBSAMPLE:
    if len(df) > N_SAMPLES:
        df = df.sample(n=N_SAMPLES, random_state=RANDOM_STATE)
        print(f"\nUsando una muestra de {N_SAMPLES} filas para entrenar.")
    else:
        print(f"\nEl dataset tiene {len(df)} filas, no se aplica submuestreo.")
else:
    print("\nSe usa el dataset completo sin submuestreo.")

# Definir X e y
X = df["review"].values
y = df["label"].values

# ============================================================
# 3. SPLIT TRAIN/TEST
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"\nTamaño train: {len(X_train)}  |  Tamaño test: {len(X_test)}")

print("\nTrain - conteo de etiquetas:")
print(pd.Series(y_train).value_counts())
print("\nTrain - proporciones:")
print(pd.Series(y_train).value_counts(normalize=True))

print("\nTest - conteo de etiquetas:")
print(pd.Series(y_test).value_counts())
print("\nTest - proporciones:")
print(pd.Series(y_test).value_counts(normalize=True))

# ============================================================
# 4. REPRESENTACIÓN TF-IDF
# ============================================================

vectorizer = TfidfVectorizer(
    max_features=MAX_FEATURES,
    ngram_range=NGRAM_RANGE,
    min_df=MIN_DF,
    stop_words=STOP_WORDS
)

print("\nAjustando TF-IDF...")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Dimensión de características (nº de columnas TF-IDF):",
      X_train_vec.shape[1])

# ============================================================
# 5. FUNCIÓN GENÉRICA PARA ENTRENAR + TESTEAR (CON CV)
# ============================================================

def entrenar_y_testear(nombre_modelo, clf, X_train_vec, y_train, X_test_vec, y_test):
    """
    Entrena el modelo, hace validación cruzada en el train
    y luego evalúa en el test.
    Devuelve un diccionario con los resultados principales.
    """

    print("\n========================================")
    print(f"ENTRENANDO {nombre_modelo}")
    print("========================================")

    # ----- 1. Validación cruzada en el conjunto de entrenamiento -----
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(
        clf,
        X_train_vec,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(f"F1 CV (3-fold) para {nombre_modelo}: "
          f"media={cv_scores.mean():.4f}  std={cv_scores.std():.4f}")

    # ----- 2. Entrenamiento en todo el train -----
    clf.fit(X_train_vec, y_train)

    # ----- 3. Evaluación en el conjunto de test -----
    y_pred = clf.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"\nAccuracy {nombre_modelo}: {acc:.4f}")
    print(f"F1-score {nombre_modelo}: {f1:.4f}")

    print(f"\nReporte de clasificación {nombre_modelo}:")
    print(classification_report(y_test, y_pred))

    print(f"Matriz de confusión {nombre_modelo} "
          f"(filas = verdadero, columnas = predicho):")
    print(confusion_matrix(y_test, y_pred))

    # Diccionario con todos los resultados
    resultados_dict = {
        "model": nombre_modelo,
        "accuracy_test": acc,
        "f1_test": f1,
        "f1_cv_mean": cv_scores.mean(),
        "f1_cv_std": cv_scores.std()
    }

    return resultados_dict


# ============================================================
# 6. EXPERIMENTOS CON SVM
# ============================================================

resultados = []

svm_experimentos = [
    {"nombre": "svm_C0.1",  "C": 0.1},
    {"nombre": "svm_C1.0",  "C": 1.0},
    {"nombre": "svm_C10.0", "C": 10.0},
]

for exp in svm_experimentos:
    svm = LinearSVC(
        C=exp["C"],
        class_weight="balanced",
        random_state=RANDOM_STATE
    )

    res = entrenar_y_testear(
        nombre_modelo=exp["nombre"],
        clf=svm,
        X_train_vec=X_train_vec,
        y_train=y_train,
        X_test_vec=X_test_vec,
        y_test=y_test
    )

    res["type"] = "SVM"
    res["C"] = exp["C"]
    resultados.append(res)

# ============================================================
# 7. EXPERIMENTOS CON RED NEURONAL MULTICAPA (MLP)
# ============================================================

mlp_experimentos = [
    {
        "nombre": "mlp_128_relu",
        "hidden_layer_sizes": (128,),
        "alpha": 1e-4,
        "activation": "relu"
    },
    {
        "nombre": "mlp_256_tanh",
        "hidden_layer_sizes": (256,),
        "alpha": 1e-4,
        "activation": "tanh"
    },
    {
        "nombre": "mlp_128x64_logistic",
        "hidden_layer_sizes": (128, 64),
        "alpha": 1e-3,
        "activation": "logistic"
    }
]

for exp in mlp_experimentos:
    mlp = MLPClassifier(
        hidden_layer_sizes=exp["hidden_layer_sizes"],
        activation=exp["activation"],   
        solver="adam",
        alpha=exp["alpha"],
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=5,
        early_stopping=True,
        n_iter_no_change=3,
        random_state=RANDOM_STATE,
        verbose=True
    )

    res = entrenar_y_testear(
        nombre_modelo=exp["nombre"],
        clf=mlp,
        X_train_vec=X_train_vec,
        y_train=y_train,
        X_test_vec=X_test_vec,
        y_test=y_test
    )

    res["type"] = "MLP"
    res["hidden_layer_sizes"] = str(exp["hidden_layer_sizes"])
    res["alpha"] = exp["alpha"]
    res["activation"] = exp["activation"]   # ← guardamos el tipo de activación
    resultados.append(res)


# ============================================================
# 8. RESUMEN FINAL DE EXPERIMENTOS
# ============================================================

resultados_df = pd.DataFrame(resultados)
print("\n================= RESUMEN FINAL DE EXPERIMENTOS =================")
print(resultados_df)

# (Opcional) guardar a CSV para usar en el reporte/gráficas
resultados_csv_path = os.path.join(BASE_DIR, "resultados_experimentos.csv")
resultados_df.to_csv(resultados_csv_path, index=False)
print(f"\nResultados guardados en: {resultados_csv_path}")
