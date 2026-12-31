import pickle
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
from src.config import DATA_PATH, SHEET_NAME, MODEL_PATH, FEATURE_COLS, TARGET_COL

# 1. Baca dataset & bersihkan duplikat
df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME)
df = df.drop_duplicates().reset_index(drop=True)

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# 2. Encode label kelas ke angka (0..6)
le = LabelEncoder()
y_enc = le.fit_transform(y)

# 3. Stratified Split 80:20
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# 4. Cari nilai k terbaik (5-fold CV) dengan StandardScaler (mean)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
k_values = list(range(1, 22, 2))
cv_scores = []

for k in k_values:
    pipe_k = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k, metric="euclidean"),
    )
    scores = cross_val_score(pipe_k, X_train, y_train, cv=cv, scoring="accuracy")
    cv_scores.append(scores.mean())

best_k = k_values[cv_scores.index(max(cv_scores))]
print(f"Nilai k terbaik: {best_k} (CV Accuracy: {max(cv_scores):.4f})")

# 5. Latih model final & evaluasi pada data test
pipe = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=best_k, metric="euclidean"),
)
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_, digits=4))

# 6. Simpan package sesuai format src/predictor.py
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
package = {
    "model": pipe,
    "feature_names": list(X_train.columns),
    "class_labels": {i: label for i, label in enumerate(le.classes_)},
}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(package, f)

print(f"\nModel berhasil disimpan ke: {MODEL_PATH}")