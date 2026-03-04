# 🌍 Climate Tweet Classifier (NLP + Streamlit)

Application web permettant de classifier des tweets liés au changement climatique à l'aide de modèles de Machine Learning.

L'application prédit si un tweet :

- nie le changement climatique
- est neutre
- soutient le changement climatique
- est informatif

Le projet utilise **Scikit-Learn** pour l'entraînement des modèles et **Streamlit** pour l'interface web.

---

# 🚀 Application en ligne

👉 https://climate-tweet-classifier-app-2gswoxopgmqduxchjhautb.streamlit.app/

---

# 🧠 Modèles utilisés

Deux modèles supervisés ont été entraînés :

### Naive Bayes
- Vectorisation : **TF-IDF**
- Modèle : `MultinomialNB`

### SVM
- Vectorisation : **TF-IDF**
- Modèle : `LinearSVC`

Après comparaison des performances, **SVM + TF-IDF** obtient les meilleurs résultats.

---

# 📊 Classes prédites

| Label | Signification |
|------|---------------|
| -1 | Climate change denial |
| 0 | Neutral |
| 1 | Believes in climate change |
| 2 | Informational tweet |

---

# ✨ Fonctionnalités de l'application

L'application Streamlit permet :

### 🔎 Prédiction d'un tweet
L'utilisateur peut entrer un tweet et obtenir la prédiction des deux modèles.

### 📂 Analyse d'un fichier CSV
Il est possible d'uploader un fichier CSV contenant une liste de tweets et d'obtenir les prédictions automatiquement.

Le fichier résultant peut être téléchargé.

---

# 📁 Structure du projet

Climate-Tweet-Classifier-Streamlit
│

├── app.py

├── analyse_tweet.ipynb

├── model_nb_tfidf.joblib

├── model_svm_tfidf.joblib

├── twitter_sentiment_data.csv

├── requirements.txt

└── README.md


---

# ⚙️ Installation locale

### Cloner le projet :

git clone https://github.com/YOUR_USERNAME/Climate-Tweet-Classifier-Streamlit.git
cd Climate-Tweet-Classifier-Streamlit

### Installer les dépendances :

pip install -r requirements.txt

### Lancer l'application :

streamlit run app.py

# 🛠 Technologies utilisées

Python

Scikit-Learn

Pandas

Streamlit

TF-IDF Vectorization

Naive Bayes

Support Vector Machines

---

# 📈 Dataset

Dataset de tweets annotés concernant les opinions sur le changement climatique.

Chaque tweet est classé selon son attitude face au changement climatique.

