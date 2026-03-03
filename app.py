import re
import string
import joblib
import pandas as pd
import streamlit as st

# =========================
# Config
# =========================
st.set_page_config(page_title="Climate Tweet Classifier", page_icon="🌍", layout="centered")

NB_MODEL_PATH = "model_nb_tfidf.joblib"
SVM_MODEL_PATH = "model_svm_tfidf.joblib"

# Adapte ce mapping si tu veux des libellés plus parlants
LABEL_MAP = {
    -1: "Against / Climato-sceptique",
     0: "Neutre",
     1: "For / Croit au réchauffement",
     2: "Informatif"
}

# =========================
# Nettoyage (doit matcher ton notebook)
# =========================
URL_RE = re.compile(r"http\S+|www\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
NUM_RE = re.compile(r"\b\d+\b")

def clean_tweet(text: str) -> str:
    if text is None:
        return ""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = HASHTAG_RE.sub(r"\1", text)  # '#climat' -> 'climat'
    text = NUM_RE.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource
def load_models():
    nb = joblib.load(NB_MODEL_PATH)
    svm = joblib.load(SVM_MODEL_PATH)
    return nb, svm

def label_to_name(label):
    try:
        return LABEL_MAP[int(label)]
    except Exception:
        return str(label)

# =========================
# UI
# =========================
st.title("🌍 Climate Tweet Classifier")
st.write("Prédit la classe d’un tweet avec deux modèles : **Naive Bayes (TF-IDF)** et **SVM (TF-IDF)**.")

with st.expander("ℹ️ Détails des classes", expanded=False):
    st.write(pd.DataFrame(
        {"Label": list(LABEL_MAP.keys()), "Signification": list(LABEL_MAP.values())}
    ).sort_values("Label"))

try:
    nb_model, svm_model = load_models()
except FileNotFoundError as e:
    st.error(f"Fichier modèle introuvable : {e}. Vérifie que les .joblib sont bien à côté de app.py")
    st.stop()

tweet = st.text_area("Entre un tweet (en anglais)", height=120, placeholder="Ex: Climate change is real and we must act now!")

col1, col2 = st.columns(2)
with col1:
    run_predict = st.button("🔎 Prédire", type="primary")
with col2:
    show_clean = st.checkbox("Afficher le texte nettoyé")

if run_predict:
    if not tweet.strip():
        st.warning("Merci d’entrer un tweet.")
        st.stop()

    cleaned = clean_tweet(tweet)
    if show_clean:
        st.code(cleaned, language="text")

    # Les pipelines attendent une liste/array de textes
    X = [cleaned]

    pred_nb = nb_model.predict(X)[0]
    pred_svm = svm_model.predict(X)[0]

    st.subheader("Résultats")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Naive Bayes", label_to_name(pred_nb))
    with c2:
        st.metric("SVM (LinearSVC)", label_to_name(pred_svm))

    # Probabilités NB (disponibles)
    if hasattr(nb_model, "predict_proba"):
        st.subheader("Probabilités (Naive Bayes)")
        proba = nb_model.predict_proba(X)[0]
        classes = nb_model.classes_
        proba_df = pd.DataFrame({
            "Classe": [label_to_name(c) for c in classes],
            "Probabilité": proba
        }).sort_values("Probabilité", ascending=False)

        st.dataframe(proba_df, use_container_width=True)