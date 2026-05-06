import streamlit as st
import cv2
import numpy as np
import pickle
import matplotlib.pyplot as plt

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Détection Dysgraphie",
    page_icon="✍️",
    layout="centered"
)

# =========================
# CSS
# =========================
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 800;
        color: #1a237e;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        text-align: center;
        color: #555;
        font-size: 0.95rem;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        font-size: 1.3rem;
        font-weight: 700;
        text-align: center;
        margin: 1rem 0;
    }
    .dysgraphic { background: #ffebee; color: #b71c1c; border: 2px solid #ef9a9a; }
    .typical    { background: #e8f5e9; color: #1b5e20; border: 2px solid #a5d6a7; }
    .metric-card {
        background: #f5f5f5;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        text-align: center;
        margin: 0.3rem;
    }
    .info-box {
        background: #e3f2fd;
        border-left: 4px solid #1565c0;
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin: 1rem 0;
        font-size: 0.92rem;
        color: #1a237e;
    }
</style>
""", unsafe_allow_html=True)

# =========================
# LOAD MODEL + TOOLS
# =========================
@st.cache_resource
def load_models():
    model         = pickle.load(open("model.pkl",         "rb"))
    scaler        = pickle.load(open("scaler.pkl",        "rb"))
    label_encoder = pickle.load(open("label_encoder.pkl", "rb"))
    return model, scaler, label_encoder

try:
    model, scaler, label_encoder = load_models()
except FileNotFoundError as e:
    st.error(f"❌ Fichier manquant : {e}\nAssurez-vous que model.pkl, scaler.pkl et label_encoder.pkl sont dans le même dossier.")
    st.stop()

# =========================
# PREPROCESSING
# =========================
def preprocess_image(img, target_size=(128, 128)):
    resized  = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    clahe    = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized)
    _, binary = cv2.threshold(enhanced, 0, 255,
                               cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel  = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(binary,  cv2.MORPH_OPEN,  kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=1)
    normalized = cleaned.astype(np.float32) / 255.0
    return normalized, binary, enhanced

# =========================
# FEATURE EXTRACTION (37) — identique au training
# =========================
def extract_features(img):
    norm, binary, _ = preprocess_image(img)
    features = []

    # A (3)
    features += [np.mean(norm), np.std(norm), np.sum(norm > 0.5) / norm.size]

    # B (8)
    h_proj = norm.sum(axis=1)
    v_proj = norm.sum(axis=0)
    features += [
        np.mean(h_proj), np.std(h_proj), np.max(h_proj),
        np.mean(v_proj), np.std(v_proj), np.max(v_proj),
        np.mean(np.abs(np.diff(h_proj))),
        np.mean(np.abs(np.diff(v_proj)))
    ]

    # C (3)
    img_u8 = (norm * 255).astype(np.uint8)
    gx  = cv2.Sobel(img_u8, cv2.CV_64F, 1, 0)
    gy  = cv2.Sobel(img_u8, cv2.CV_64F, 0, 1)
    mag = np.sqrt(gx**2 + gy**2)
    features += [np.mean(mag), np.std(mag), np.max(mag)]

    # D (9)
    angle = np.arctan2(gy, gx) * 180 / np.pi
    hist, _ = np.histogram(angle.ravel(), bins=9, range=(-180, 180))
    hist = hist / (hist.sum() + 1e-8)
    features += list(hist)

    # E (3)
    binary_u8  = (binary > 0).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_u8)
    n_components = num_labels - 1
    features.append(n_components)
    if n_components > 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        features += [np.mean(areas), np.std(areas)]
    else:
        features += [0, 0]

    # F (11)
    m  = cv2.moments(binary_u8)
    hu = cv2.HuMoments(m).flatten()
    features += list(hu[:4])

    edges = cv2.Canny(img_u8, 100, 200)
    features += [np.sum(edges) / edges.size, np.mean(edges), np.std(edges)]

    h, w = binary.shape
    features += [
        h / (w + 1e-8),
        np.sum(binary > 0) / (h * w + 1e-8),
        np.mean(binary, axis=0).std(),
        np.mean(binary, axis=1).std()
    ]

    return np.array(features, dtype=np.float64).reshape(1, -1)

# =========================
# UI
# =========================
st.markdown('<div class="main-title">✍️ Détection de la Dysgraphie</div>', unsafe_allow_html=True)


st.markdown('<div class="info-box">📌 <b>Comment utiliser :</b> Chargez une photo d\'un échantillon d\'écriture manuscrite sur papier blanc. Le système analysera automatiquement le style d\'écriture et détectera les signes potentiels de dysgraphie.</div>', unsafe_allow_html=True)

st.markdown("---")

# Modèle info
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f'<div class="metric-card">🤖 <b>Modèle</b><br>{type(model).__name__}</div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card">📊 <b>Features</b><br>{scaler.n_features_in_} caractéristiques</div>', unsafe_allow_html=True)
with col3:
    st.markdown(f'<div class="metric-card">🎯 <b>Accuracy</b><br>~80%</div>', unsafe_allow_html=True)

st.markdown("---")

uploaded_file = st.file_uploader(
    "📁 Choisissez une image d'écriture manuscrite",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    if img is None:
        st.error("❌ Impossible de lire l'image. Essayez un autre fichier.")
        st.stop()

    # Affichage de l'image + prétraitement côte à côte
    norm, binary, enhanced = preprocess_image(img)

    st.subheader("🖼️ Visualisation du prétraitement")
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    titles = ["Originale", "CLAHE", "Binarisation", "Normalisée"]
    imgs   = [cv2.resize(img, (128,128)), enhanced, binary, (norm*255).astype(np.uint8)]
    for ax, im, title in zip(axes, imgs, titles):
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    if st.button("🔍 Analyser et Prédire", use_container_width=True, type="primary"):
        with st.spinner("Analyse en cours..."):
            features = extract_features(img)

            # Vérification compatibilité
            if features.shape[1] != scaler.n_features_in_:
                st.error(f"❌ Erreur : {features.shape[1]} features extraites, {scaler.n_features_in_} attendues.")
                st.stop()

            features_sc = scaler.transform(features)
            prediction  = model.predict(features_sc)[0]
            result      = label_encoder.inverse_transform([prediction])[0]

            # Probabilité (si disponible)
            confidence_str = ""
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(features_sc)[0]
                conf  = max(proba) * 100
                confidence_str = f" — Confiance : {conf:.1f}%"

        st.subheader("📋 Résultat de l'Analyse")

        if result == "dysgraphic":
            st.markdown(f'<div class="result-box dysgraphic">⚠️ Écriture Dysgraphique Détectée{confidence_str}</div>', unsafe_allow_html=True)
            st.warning("""
**Signes détectés :** L'écriture présente des caractéristiques associées à la dysgraphie :
- Irrégularité dans la formation des lettres
- Espacement non uniforme
- Alignement instable des lignes

> ⚕️ *Ce résultat est informatif uniquement et ne constitue pas un diagnostic médical.*
""")
        else:
            st.markdown(f'<div class="result-box typical">✅ Écriture Typique (Normale){confidence_str}</div>', unsafe_allow_html=True)
            st.success("""
**Analyse :** L'écriture présente des caractéristiques d'une écriture normale :
- Formation des lettres régulière
- Espacement cohérent
- Alignement stable des lignes
""")

        # Features clés
        st.subheader("📊 Indicateurs Clés Analysés")
        feat_flat = features.flatten()

        f_col1, f_col2, f_col3, f_col4 = st.columns(4)
        with f_col1:
            st.metric("Densité pixels", f"{feat_flat[2]:.3f}")
        with f_col2:
            st.metric("Variation gradients", f"{feat_flat[12]:.2f}")
        with f_col3:
            st.metric("Nb composantes", f"{int(feat_flat[23])}")
        with f_col4:
            st.metric("Variation lignes", f"{feat_flat[9]:.3f}")


