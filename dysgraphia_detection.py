"""
-----------------------------------------------------------
 DÉTECTION DE LA DYSGRAPHIE — DATASET RÉEL
 Master 1 STIC - APM.02 - Université Constantine 2
 Dr. NECIBI Khaled - 2025/2026
-----------------------------------------------------------
"""

# -----------------------
# SECTION 1 : IMPORTS
# -----------------------
import os
import glob
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
import sys
sys.stdout.reconfigure(encoding='utf-8')
import pickle

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

print("=" * 60)
print("  DETECTION DE LA DYSGRAPHIE - APM.02 - M1 STIC")
print("  Dataset REEL")
print("=" * 60)


# ---------------------------------------
# SECTION 2 : CHARGEMENT DU DATASET RÉEL
# ---------------------------------------

DATASET_PATH = "C:/Users/MicroSoft/Desktop/projetapm2/dataset total"

# Mappage dossier → étiquettes
CLASS_MAP = {
    "regular":   {"label_type": "typical",    "label_quality": "regular"},
    "irregular": {"label_type": "dysgraphic", "label_quality": "irregular"},
}

def load_dataset(dataset_path, class_map):
    """
    Charge toutes les images depuis les sous-dossiers du dataset.
    Retourne : liste d'images (numpy), DataFrame des etiquettes.
    """
    images, records = [], []
    for folder, labels in class_map.items():
        folder_path = os.path.join(dataset_path, folder)
        extensions  = ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG"]
        files = []
        for ext in extensions:
            files.extend(glob.glob(os.path.join(folder_path, ext)))

        print(f"  Dossier '{folder}' : {len(files)} images trouvées")
        for fpath in files:
            img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                images.append(img)
                records.append({
                    "filename":      os.path.basename(fpath),
                    "label_type":    labels["label_type"],
                    "label_quality": labels["label_quality"],
                    "orig_height":   img.shape[0],
                    "orig_width":    img.shape[1],
                })
            else:
                print(f"    ⚠ Impossible de lire : {fpath}")

    df = pd.DataFrame(records)
    return images, df

print("\nChargement du dataset...")
images, df = load_dataset(DATASET_PATH, CLASS_MAP)

print(f"\n  Total images chargees : {len(images)}")
print("\nDistribution des classes :")
print(df["label_type"].value_counts().to_string())
print("\nDistribution des qualites :")
print(df["label_quality"].value_counts().to_string())
print(f"\nResolution originale (exemple) : {df['orig_height'].describe().round(0)['mean']:.0f} x {df['orig_width'].describe().round(0)['mean']:.0f} pixels (moyenne)")


# -------------------------------------
# SECTION 3 : PRÉTRAITEMENT DES IMAGES
# -------------------------------------

def preprocess_image(img, target_size=(128, 128)):
    """
    Pipeline de pretraitement complet :
      1. Redimensionnement
      2. Amelioration contraste (CLAHE)
      3. Binarisation adaptative (Otsu)
      4. Debruitage morphologique
      5. Normalisation [0,1]
    """
    # 1. Redimensionnement
    resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

    # 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)

    # 3. Seuillage adaptatif d'Otsu
    _, binary = cv2.threshold(enhanced, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # 4. Morphologie : ouverture (dénoise) + fermeture (combler lacunes)
    kernel  = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary,  cv2.MORPH_OPEN,  kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 5. Normalisation
    normalized = cleaned.astype(np.float32) / 255.0
    return normalized, binary, enhanced


# Visualisation du prétraitement sur des exemples réels
print("\nVisualisation du pretraitement...")
typical_idx    = df[df["label_type"] == "typical"].index[0]
dysgraphic_idx = df[df["label_type"] == "dysgraphic"].index[0]

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
fig.suptitle("Etape 2 : Pretraitement des Images Reelles", fontsize=14, fontweight="bold")

for row, (idx, title) in enumerate([(typical_idx, "Ecriture TYPIQUE (regular)"),
                                     (dysgraphic_idx, "Ecriture DYSGRAPHIQUE (irregular)")]):
    orig = images[idx]
    norm, binary, enhanced = preprocess_image(orig)
    axes[row, 0].imshow(orig,     cmap="gray"); axes[row, 0].set_title(f"{title}\nImage Originale")
    axes[row, 1].imshow(enhanced, cmap="gray"); axes[row, 1].set_title("CLAHE\n(Amélioration contraste)")
    axes[row, 2].imshow(binary,   cmap="gray"); axes[row, 2].set_title("Binarisation Otsu\n(Seuillage)")
    axes[row, 3].imshow(norm,     cmap="gray"); axes[row, 3].set_title("Image Normalisée\n(Finale)")
    for ax in axes[row]: ax.axis("off")

plt.tight_layout()
plt.savefig("preprocessing_results.png", dpi=150, bbox_inches="tight")
plt.show()
print("  → Sauvegarde : preprocessing_results.png")


# ------------------------------------------
# SECTION 4 : EXTRACTION DE CARACTÉRISTIQUES
# ------------------------------------------

def extract_features(img):
    """
    Extrait 37 caracteristiques visuelles d'une image d'ecriture.
    """
    norm, binary, _ = preprocess_image(img)
    features = {}

    # ── A. Statistiques globales ──
    features["pixel_mean"]    = float(np.mean(norm))
    features["pixel_std"]     = float(np.std(norm))
    features["pixel_density"] = float(np.sum(norm > 0.5) / norm.size)

    # ── B. Projections horizontale / verticale ──
    h_proj = norm.sum(axis=1)
    v_proj = norm.sum(axis=0)
    features["h_proj_mean"]      = float(np.mean(h_proj))
    features["h_proj_std"]       = float(np.std(h_proj))
    features["h_proj_max"]       = float(np.max(h_proj))
    features["v_proj_mean"]      = float(np.mean(v_proj))
    features["v_proj_std"]       = float(np.std(v_proj))
    features["v_proj_max"]       = float(np.max(v_proj))
    features["h_proj_variation"] = float(np.mean(np.abs(np.diff(h_proj))))
    features["v_proj_variation"] = float(np.mean(np.abs(np.diff(v_proj))))

    # ── C. Gradients HOG simplifié ──
    img_u8 = (norm * 255).astype(np.uint8)
    gx = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.sqrt(gx**2 + gy**2)
    angle     = np.arctan2(gy, gx) * 180 / np.pi

    features["gradient_mean"] = float(np.mean(magnitude))
    features["gradient_std"]  = float(np.std(magnitude))
    features["gradient_max"]  = float(np.max(magnitude))

    hist, _ = np.histogram(angle.ravel(), bins=9, range=(-180, 180),
                            weights=magnitude.ravel())
    hist = hist / (hist.sum() + 1e-8)
    for i, v in enumerate(hist):
        features[f"hog_bin_{i}"] = float(v)

    # ── D. Composantes connexes ──
    binary_u8 = (binary > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_u8)
    n_components = num_labels - 1
    features["n_components"] = float(n_components)

    if n_components > 0:
        areas   = stats[1:, cv2.CC_STAT_AREA]
        widths  = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        features["comp_area_mean"]   = float(np.mean(areas))
        features["comp_area_std"]    = float(np.std(areas))
        features["comp_width_mean"]  = float(np.mean(widths))
        features["comp_height_mean"] = float(np.mean(heights))
        features["comp_aspect_mean"] = float(np.mean(widths / (heights + 1e-8)))
    else:
        for k in ["comp_area_mean","comp_area_std","comp_width_mean",
                  "comp_height_mean","comp_aspect_mean"]:
            features[k] = 0.0

    # ── E. Texture LBP simplifiée ──
    def lbp_simple(gray, radius=1):
        lbp = np.zeros_like(gray, dtype=np.uint8)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(gray, dy, axis=0), dx, axis=1)
                lbp += (shifted >= gray).astype(np.uint8)
        return lbp

    lbp = lbp_simple(img_u8)
    hist_lbp, _ = np.histogram(lbp.ravel(), bins=8, range=(0, 8))
    hist_lbp = hist_lbp / (hist_lbp.sum() + 1e-8)
    for i, v in enumerate(hist_lbp):
        features[f"lbp_bin_{i}"] = float(v)

    return features


# Extraction sur tout le dataset
print(f"\nExtraction des caractéristiques sur {len(images)} images...")
all_features = []
for i, img in enumerate(images):
    all_features.append(extract_features(img))
    if (i + 1) % 50 == 0:
        print(f"  → {i+1}/{len(images)} traitées")

feature_df = pd.DataFrame(all_features)
print(f"\n  Vecteur de caracteristiques : {feature_df.shape[1]} features par image")

# Visualisation des features discriminantes
print("Visualisation des features...")
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Etape 3 : Distributions des Features par Classe", fontsize=14, fontweight="bold")

feature_df_vis = feature_df.copy()
feature_df_vis["label_type"] = df["label_type"].values

key_features  = ["pixel_density", "gradient_std", "n_components",
                  "h_proj_variation", "comp_area_std", "comp_aspect_mean"]
feature_titles = ["Densite de Pixels", "Variation des Gradients",
                   "Nombre de Composantes", "Irregularite des Lignes",
                   "Variabilite de Taille (Lettres)", "Ratio Largeur/Hauteur"]
colors = {"typical": "#1976D2", "dysgraphic": "#D32F2F"}

for ax, feat, title in zip(axes.ravel(), key_features, feature_titles):
    for lbl, grp in feature_df_vis.groupby("label_type"):
        ax.hist(grp[feat], bins=20, alpha=0.6, label=lbl, color=colors[lbl], edgecolor="white")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel(feat, fontsize=9)
    ax.set_ylabel("Fréquence")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("feature_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("  → Sauvegardé : feature_analysis.png")


# -------------------------------------
# SECTION 5 : ENTRAÎNEMENT DES MODÈLES
# -------------------------------------

X = feature_df.values
le_type = LabelEncoder()
y = le_type.fit_transform(df["label_type"].values)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)

print(f"\nDonnees d'entraînement : {X_train.shape[0]} images")
print(f"Donnees de test        : {X_test.shape[0]} images")
print(f"Classes : {le_type.classes_}")

models = {
    "SVM (RBF)":     SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42),
    "KNN (k=5)":     KNeighborsClassifier(n_neighbors=5, metric="euclidean"),
}

results = {}
print("\n" + "=" * 58)
print("  ENTRAÎNEMENT & EVALUATION")
print("=" * 58)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, clf in models.items():   # 🔴 بدل model → clf باش ما تديرش override
    clf.fit(X_train_sc, y_train)

    y_pred = clf.predict(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred)

    cv_scores = cross_val_score(clf, X_train_sc, y_train, cv=skf, scoring="accuracy")

    results[name] = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "confusion_matrix": cm,
        "y_pred": y_pred,
        "model": clf,   # ✅ نحفظ model الصحيح
    }

    print(f"\n{'─'*50}")
    print(f"  ▶ {name}")
    print(f"  Accuracy  : {acc:.4f}  ({acc:.2%})")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  CV 5-Fold : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    print(classification_report(
        y_test, y_pred,
        target_names=le_type.classes_,
        zero_division=0
    ))
# --------------------------------------------
# SECTION 6 : VISUALISATIONS DES RÉSULTATS
# --------------------------------------------

# 6.1 Matrices de confusion
print("Generation des matrices de confusion...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Matrices de Confusion — Classification Typique vs Dysgraphique",
             fontsize=13, fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    cm = res["confusion_matrix"]
    # Normalisation en %
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    annot  = np.array([[f"{v}\n({p:.1f}%)" for v, p in zip(row_v, row_p)]
                        for row_v, row_p in zip(cm, cm_pct)])
    sns.heatmap(cm, annot=annot, fmt="", cmap="Blues",
                xticklabels=le_type.classes_, yticklabels=le_type.classes_,
                ax=ax, linewidths=0.5, linecolor="white",
                cbar_kws={"shrink": 0.8}, annot_kws={"size": 11})
    ax.set_title(f"{name}\nAcc: {res['accuracy']:.2%} | F1: {res['f1']:.2%}",
                 fontweight="bold")
    ax.set_xlabel("Prédiction"); ax.set_ylabel("Vérité Terrain")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.show()
print("  → Sauvegarde : confusion_matrices.png")

# 6.2 Comparaison des métriques
print("Comparaison des metriques...")
metrics_keys   = ["accuracy", "precision", "recall", "f1"]
metrics_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
model_names    = list(results.keys())
x = np.arange(len(metrics_keys))
width = 0.25
palette = ["#1976D2", "#388E3C", "#F57C00"]

fig, ax = plt.subplots(figsize=(13, 6))
for i, (mname, color) in enumerate(zip(model_names, palette)):
    vals = [results[mname][mk] for mk in metrics_keys]
    bars = ax.bar(x + i * width, vals, width, label=mname, color=color, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.2%}", ha="center", va="bottom", fontsize=8, fontweight="bold")

ax.set_xticks(x + width)
ax.set_xticklabels(metrics_labels, fontsize=11)
ax.set_ylabel("Score", fontsize=12)
ax.set_ylim(0, 1.18)
ax.set_title("Comparaison des Performances des Modèles\n(Dataset Réel)", fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("  → Sauvegardé : model_comparison.png")

# 6.3 Importance des features (Random Forest)
print("Importance des features...")
rf_model   = results["Random Forest"]["model"]
feat_imp   = rf_model.feature_importances_
feat_names = feature_df.columns.tolist()
top_n      = 15
top_idx    = np.argsort(feat_imp)[-top_n:]

fig, ax = plt.subplots(figsize=(12, 6))
colors_bar = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
bars = ax.barh([feat_names[i] for i in top_idx], feat_imp[top_idx], color=colors_bar)
ax.set_xlabel("Importance (Gini)", fontsize=12)
ax.set_title(f"Top {top_n} Features les Plus Discriminantes\n(Random Forest — Dataset Réel)",
             fontsize=13, fontweight="bold")
ax.grid(True, axis="x", alpha=0.3)
for bar, val in zip(bars, feat_imp[top_idx]):
    ax.text(val + 0.0005, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
print("  → Sauvegardé : feature_importance.png")

# 6.4 Validation croisée
print("Validation croisee...")
fig, ax = plt.subplots(figsize=(9, 5))
cv_means = [results[n]["cv_mean"] for n in model_names]
cv_stds  = [results[n]["cv_std"]  for n in model_names]
bars = ax.bar(model_names, cv_means, yerr=cv_stds, capsize=10,
              color=palette, alpha=0.85, edgecolor="white")
for bar, mean, std in zip(bars, cv_means, cv_stds):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + std + 0.008,
            f"{mean:.2%}±{std:.2%}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Accuracy Moyenne (5-Fold CV)", fontsize=12)
ax.set_title("Validation Croisee Stratifiée 5-Fold\n(Dataset Reel)", fontsize=13, fontweight="bold")
ax.set_ylim(0, 1.2)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
ax.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("cross_validation.png", dpi=150, bbox_inches="tight")
plt.show()
print("  → Sauvegarde : cross_validation.png")


# -----------------------------------
# SECTION 7 : TABLEAU RÉCAPITULATIF
# -----------------------------------

print("\n" + "=" * 65)
print("  TABLEAU RECAPITULATIF FINAL")
print("=" * 65)

summary = pd.DataFrame([{
    "Modèle":    name,
    "Accuracy":  f"{res['accuracy']:.4f}",
    "Precision": f"{res['precision']:.4f}",
    "Recall":    f"{res['recall']:.4f}",
    "F1-Score":  f"{res['f1']:.4f}",
    "CV Mean":   f"{res['cv_mean']:.4f}",
    "CV Std":    f"±{res['cv_std']:.4f}",
} for name, res in results.items()])
print(summary.to_string(index=False))
best_model_name = max(results, key=lambda n: results[n]["f1"])
best_model = results[best_model_name]["model"]
print(f"\n✔ Meilleur modèle (F1-Score) : {best_model}")
print(f"  Accuracy  : {results[best_model_name]['accuracy']:.4f}")
print(f"  F1-Score  : {results[best_model_name]['f1']:.4f}")
print(f"  CV Mean   : {results[best_model_name]['cv_mean']:.4f}")

pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(le_type, open("label_encoder.pkl", "wb"))

print("""
------------------------------------------------------------
  PIPELINE COMPLET TERMINE
------------------------------------------------------------
  Dataset reel : regular (typical) + irregular (dysgraphic)
  Pretraitement : CLAHE + Otsu + Morphologie + Normalisation
  Features : 37 (statistiques, HOG, composantes, LBP)
  Modeles : SVM (RBF), Random Forest, KNN
  Evaluation : Accuracy, Precision, Recall, F1, CV 5-Fold
------------------------------------------------------------
""") 