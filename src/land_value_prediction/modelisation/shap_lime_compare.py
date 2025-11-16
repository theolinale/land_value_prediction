import streamlit as st
import pandas as pd
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt
import pickle
import sys
import os

# =====================================
# 1. Ajouter src/ au PYTHONPATH
# =====================================

# Forcer l'ajout du répertoire src/ dans le PYTHONPATH
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_PATH = os.path.join(PROJECT_ROOT, "src")

if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)


from land_value_prediction.modelisation.modelisation_prix import run_preprocessing


# =====================================
# 2. Chargement du modèle
# =====================================
@st.cache_resource
def load_model():
    with open("models/xgb_model.pkl", "rb") as f:
        model = pickle.load(f)
    return model


# =====================================
# 3. Chargement des données
# =====================================
@st.cache_data
def load_data():
    X_train, X_val, X_test, y_train, y_val, y_test, numeric_vars, categorical_vars = run_preprocessing()
    return X_train, X_val, X_test, y_train, y_val, y_test, numeric_vars, categorical_vars


# =====================================
# 4. Page principale Streamlit
# =====================================
st.set_page_config(page_title="XGBoost Interprétation", layout="wide")

st.title("🏡 Interprétation du modèle — XGBoost")
st.write("Dashboard d'interprétation locale et globale du modèle d’évaluation des prix immobiliers.")


# --- Charger modèle + données ---
model = load_model()
X_train, X_val, X_test, y_train, y_val, y_test, numeric_vars, categorical_vars = load_data()

st.success("Données et modèle chargés avec succès !")


# =====================================
# SECTION 1 — Feature Importances
# =====================================
st.header("📊 Importance des variables")

st.subheader("XGBoost — Feature Importance (gain)")
st.image("plots/xgb_feature_importance_gain.png")

st.subheader("SHAP Summary Plot")
st.image("plots/shap_summary_plot.png")

st.subheader("SHAP Feature Importance (barplot)")
st.image("plots/shap_importance_barplot.png")


# =====================================
# SECTION 2 — Explication locale (LIME + SHAP)
# =====================================
st.header("🔍 Interprétation locale")
idx = st.number_input(
    "Choisir un index dans le jeu de test",
    min_value=0,
    max_value=len(X_test) - 1,
    value=1234
)

row = X_test.iloc[idx:idx+1]

_pred = model.predict(row)[0]
_true = y_test.iloc[idx]

st.metric("Prédiction modèle", f"{_pred:,.2f} €/m²")
st.metric("Valeur réelle", f"{_true:,.2f} €/m²")


# ---------- LIME ----------
st.subheader("🟩 Explication LIME")

explainer = LimeTabularExplainer(
    training_data=np.array(X_train),
    feature_names=X_train.columns,
    class_names=["prix_m2"],
    mode="regression",
    discretize_continuous=True
)

exp = explainer.explain_instance(
    data_row=row.values[0],
    predict_fn=model.predict,
    num_features=10
)

lime_fig = exp.as_pyplot_figure()
st.pyplot(lime_fig)


# ---------- SHAP force plot ----------
st.subheader("🟦 SHAP Force Plot")

shap.initjs()
explainer_shap = shap.TreeExplainer(model)
shap_values = explainer_shap.shap_values(row)

# SHAP force plot — Render as image
force_plot = shap.force_plot(
    base_value=explainer_shap.expected_value,
    shap_values=shap_values,
    features=row,
    matplotlib=True
)

st.pyplot(force_plot)


# =====================================
# SECTION 3 — Courbe d’apprentissage
# =====================================
st.header("📈 Courbe d’apprentissage du modèle")

st.image("plots/xgb_learning_curve.png")


# =====================================
# SECTION 4 — Graphiques SHAP individuels
# =====================================
st.header("📌 Valeurs SHAP détaillées")

if st.checkbox("Afficher les valeurs SHAP pour l'observation"):
    st.write(pd.DataFrame({
        "feature": X_test.columns,
        "shap_value": shap_values[0]
    }).sort_values("shap_value", ascending=False))


st.info("Dashboard généré avec Streamlit ")
