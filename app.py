import re
import string
import joblib
import pandas as pd
import streamlit as st
import numpy as np

# =========================
# Config
# =========================
st.set_page_config(page_title="Climate Tweet Classifier", page_icon="🌍", layout="centered")

NB_MODEL_PATH = "model_nb_tfidf.joblib"
SVM_MODEL_PATH = "model_svm_tfidf.joblib"

LABEL_MAP = {
    -1: "Against / Climato-sceptique",
     0: "Neutre",
     1: "For / Croit au réchauffement",
     2: "Informatif"
}

LABEL_COLOR = {
    -1: "#ef4444",
     0: "#f59e0b",
     1: "#22c55e",
     2: "#3b82f6"
}

# =========================
# Nettoyage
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
    text = HASHTAG_RE.sub(r"\1", text)
    text = NUM_RE.sub(" ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =========================
# Chargement modèles
# =========================
@st.cache_resource
def load_models():
    nb = joblib.load(NB_MODEL_PATH)
    svm = joblib.load(SVM_MODEL_PATH)
    return nb, svm

def label_to_name(label):
    try:
        return LABEL_MAP[int(label)]
    except:
        return str(label)

def svm_confidence_from_scores(scores):
    scores = pd.Series(scores)
    exps = np.exp(scores - scores.max())
    conf = exps / exps.sum()
    return conf.values

# =========================
# UI
# =========================
st.title("🌍 Climate Tweet Classifier")

st.write(
"""
Application de **classification de tweets sur le changement climatique**  
Basée sur deux modèles :

• Naive Bayes (TF-IDF)  
• **SVM (LinearSVC) — modèle le plus performant**
"""
)

with st.expander("ℹ️ Détails des classes"):
    st.dataframe(
        pd.DataFrame(
            {"Label": list(LABEL_MAP.keys()), "Signification": list(LABEL_MAP.values())}
        )
    )

# Charger modèles
try:
    nb_model, svm_model = load_models()
except FileNotFoundError as e:
    st.error(f"Modèle introuvable : {e}")
    st.stop()

# =========================
# Prédiction tweet unique
# =========================
tweet = st.text_area(
    "Entrer un tweet",
    placeholder="Example: Climate change is real and we must act now."
)

col1, col2 = st.columns(2)

with col1:
    run_predict = st.button("🔎 Prédire", type="primary")

with col2:
    show_clean = st.checkbox("Afficher le texte nettoyé")

if run_predict:

    if not tweet.strip():
        st.warning("Veuillez entrer un tweet.")
        st.stop()

    cleaned = clean_tweet(tweet)

    if show_clean:
        st.code(cleaned)

    X = [cleaned]

    pred_nb = nb_model.predict(X)[0]
    pred_svm = svm_model.predict(X)[0]

    st.divider()
    st.subheader("Résultat")

    color = LABEL_COLOR[int(pred_svm)]

    st.markdown(
        f"""
        <div style="
        padding:20px;
        border-radius:10px;
        background-color:{color};
        color:white;
        font-size:22px;
        text-align:center;
        ">
        🌍 Prédiction SVM : <b>{label_to_name(pred_svm)}</b>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.metric("Naive Bayes", label_to_name(pred_nb))

    # message explicatif
    if pred_svm == -1:
        st.error("🛑 Tweet climato-sceptique.")
    elif pred_svm == 0:
        st.warning("🟠 Tweet neutre.")
    elif pred_svm == 1:
        st.success("✅ Tweet favorable au changement climatique.")
    elif pred_svm == 2:
        st.info("ℹ️ Tweet informatif.")

    # =========================
    # Confiance SVM
    # =========================
    st.subheader("Confiance du modèle SVM")

    scores = svm_model.decision_function(X)

    if len(scores.shape) > 1:
        scores = scores[0]

    classes = svm_model.classes_

    conf = svm_confidence_from_scores(scores)

    conf_df = pd.DataFrame({
        "Classe": [label_to_name(c) for c in classes],
        "Confiance": conf
    }).sort_values("Confiance", ascending=False)

    top_conf = conf_df.iloc[0]["Confiance"]

    st.progress(float(top_conf))

    st.dataframe(conf_df, use_container_width=True)

    st.caption(
        "⚠️ Les scores SVM représentent une distance à l'hyperplan, "
        "normalisée ici pour visualisation."
    )

# =========================
# CSV Upload
# =========================
st.divider()
st.header("📂 Prédire un fichier CSV")

uploaded_file = st.file_uploader(
    "Uploader un fichier CSV contenant des tweets",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.write("Aperçu du dataset :")
    st.dataframe(df.head())

    text_column = st.selectbox(
        "Choisir la colonne contenant les tweets",
        df.columns
    )

    if st.button("Lancer la prédiction CSV"):

        df["clean_text"] = df[text_column].apply(clean_tweet)

        df["prediction_nb"] = nb_model.predict(df["clean_text"])
        df["prediction_svm"] = svm_model.predict(df["clean_text"])

        df["prediction_nb_label"] = df["prediction_nb"].map(LABEL_MAP)
        df["prediction_svm_label"] = df["prediction_svm"].map(LABEL_MAP)

        st.success("Prédictions terminées")

        st.dataframe(
            df[[text_column, "prediction_nb_label", "prediction_svm_label"]],
            use_container_width=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ Télécharger les résultats",
            csv,
            "predictions_tweets.csv",
            "text/csv"
        )