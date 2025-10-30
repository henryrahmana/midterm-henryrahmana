import pandas as pd
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, f1_score
from sklearn.preprocessing import StandardScaler

# ==============================
# 1. Load dataset
# ==============================
path = r"C:\Users\henry\assignment\midterm-henryrahmana\emnist-letters-train.csv"
data = pd.read_csv(path, header=None)

y = data.iloc[:, 0].values
X = data.iloc[:, 1:].values

# ==============================
# 2. Sampling 13.000 data (26 kelas x 500)
# ==============================
sample_per_class = 500
sampled_X, sampled_y = [], []
for cls in np.unique(y):
    cls_indices = np.where(y == cls)[0]
    chosen = np.random.choice(cls_indices, sample_per_class, replace=False)
    sampled_X.append(X[chosen])
    sampled_y.append(y[chosen])

X = np.vstack(sampled_X)
y = np.hstack(sampled_y)

print("Dataset sampled shape:", X.shape, y.shape)

# ==============================
# 3. Ekstraksi fitur HOG
# ==============================
hog_features = []
for img in X:
    img_2d = img.reshape((28, 28))
    features = hog(img_2d, orientations=9, pixels_per_cell=(8,8),
                   cells_per_block=(2,2), block_norm='L2-Hys')
    hog_features.append(features)

X_hog = np.array(hog_features)
print("HOG feature shape:", X_hog.shape)

# Normalisasi fitur
scaler = StandardScaler()
X_hog = scaler.fit_transform(X_hog)

# ==============================
# 4. Definisikan model SVM
# ==============================
model = SVC(kernel='rbf', C=10, gamma='scale')

# ==============================
# 5. Evaluasi menggunakan LOOCV otomatis
# ==============================
cv = LeaveOneOut()

# cross_val_predict akan menjalankan LOOCV penuh dan mengembalikan prediksi
print("Running LOOCV... (this will take a while)")
y_pred = cross_val_predict(model, X_hog, y, cv=cv, n_jobs=-1)

# ==============================
# 6. Evaluasi hasil
# ==============================
cm = confusion_matrix(y, y_pred)
acc = accuracy_score(y, y_pred)
prec = precision_score(y, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y, y_pred, average='weighted')


print("\n=== Evaluation Results ===")
print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"F1-score : {f1:.4f}")
print("\nConfusion Matrix:")
print(cm)
