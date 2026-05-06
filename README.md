# 🧠 Détection Automatique de la Dysgraphie

🎓 **Master 1 STIC - APM.02**

---

## 📌 Description

Ce projet vise à détecter automatiquement la **dysgraphie** à partir d’images d’écriture manuscrite en utilisant des techniques de **vision par ordinateur** et de **machine learning**.

L’objectif est de différencier entre :

* ✍️ Écriture **typique**
* ⚠️ Écriture **dysgraphique**

---

## ⚙️ Pipeline du Projet

### 1️⃣ Prétraitement des images

* Redimensionnement (128x128)
* Amélioration du contraste (CLAHE)
* Binarisation (Otsu)
* Nettoyage morphologique
* Normalisation

---

### 2️⃣ Extraction des caractéristiques (37 features)

* 📊 Statistiques globales (mean, std, density)
* 📈 Projections horizontales & verticales
* 🔺 Gradients (HOG simplifié)
* 🔗 Composantes connexes
* 🧩 Texture (LBP)

---

### 3️⃣ Modèles utilisés

* 🔵 SVM (RBF)
* 🌲 Random Forest
* 📍 KNN (k=5)

---

## 📊 Résultats

| Modèle        | Accuracy | F1-Score |
| ------------- | -------- | -------- |
| SVM (RBF)     | 65%      | 65%      |
| Random Forest | 86% ✅    | 86% ✅    |
| KNN           | 70%      | 70%      |

🏆 **Meilleur modèle : Random Forest**

---

## 📊 Résultats Visuels

### 🔍 Matrices de Confusion

![Confusion Matrix](images/confusion_matrices.png)

---

### 📈 Analyse des Features

![Features](images/feature_analysis.png)

---

### 📊 Comparaison des modèles

![Models](images/model_comparison.png)

---

### 📊 Importance des Features (Random Forest)

![Importance](images/feature_importance.png)

---

### 📉 Validation croisée

![CV](images/cross_validation.png)

---

## 📌 Interprétation

* ✅ **Random Forest** : très performant, bonne généralisation
* ⚠️ **SVM** : biais vers la classe dysgraphique
* ⚖️ **KNN** : résultats moyens

---

## 🚀 Lancer le projet

### 1. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 2. Lancer l'application

```bash
streamlit run app.py
```

---

## 📁 Structure du projet

```
projetapm2/
 ├── app.py
 ├── dysgraphia_detection.py
 ├── model.pkl
 ├── scaler.pkl
 ├── label_encoder.pkl
 ├── requirements.txt
 ├── README.md
 ├── images/
 │    ├── confusion_matrices.png
 │    ├── feature_analysis.png
 │    ├── model_comparison.png
 │    ├── feature_importance.png
 │    └── cross_validation.png
```

---

## 👨‍💻 Auteur

**Meissem RIABI**

