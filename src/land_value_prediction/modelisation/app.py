import os
import warnings

import numpy as np
import pandas as pd
import pickle
import shap
from lime.lime_tabular import LimeTabularExplainer
import matplotlib.pyplot as plt
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# -------------------------------------------------------------------
# IMPORTS LOCAUX
# -------------------------------------------------------------------
from modelisation_prix import run_preprocessing
from feature_engineering import run_feature_engineering

# -------------------------------------------------------------------
# CHEMIN DU MODÈLE (xgb_model.pkl à la racine /models)
# -------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "..", "models", "xgb_model.pkl")
)

# -------------------------------------------------------------------
# 1. Chargement du modèle
# -------------------------------------------------------------------
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model

# -------------------------------------------------------------------
# 2. Chargement des datasets prétraités
# -------------------------------------------------------------------
@st.cache_resource
def load_data():
    # Preprocessing brut
    X_train, X_val, X_test, y_train, y_val, y_test, numeric_vars, categorical_vars = run_preprocessing()
    # Feature engineering (final)
    X_train_f, X_val_f, X_test_f, y_train_f, y_val_f, y_test_f = run_feature_engineering()

    return {
        "X_train": X_train_f,
        "X_val": X_val_f,
        "X_test": X_test_f,
        "y_train": y_train_f,
        "y_val": y_val_f,
        "y_test": y_test_f
    }

# -------------------------------------------------------------------
# 3. CONFIG STREAMLIT
# -------------------------------------------------------------------
st.set_page_config(page_title="Prix Immobilier IDF - XGBoost", layout="wide")

st.title("🏠 Prédiction du Prix au m² — Île-de-France")
st.markdown("### Modèle XGBoost + SHAP + LIME — Application interactive")
st.divider()

# -------------------------------------------------------------------
# Chargement modèle + données
# -------------------------------------------------------------------
with st.spinner("Chargement du modèle et des données…"):
    model = load_model()
    data = load_data()

X_train = data["X_train"]
X_val = data["X_val"]
X_test = data["X_test"]
y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

# Prédiction de base sur le test (on s’en servira partout)
y_pred = model.predict(X_test)

# Métriques globales
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
n_train = len(X_train)
n_val = len(X_val)
n_test = len(X_test)

st.success("Modèle et données chargés ✅")

# -------------------------------------------------------------------
# Onglets
# -------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Performance & Diagnostic",
    "🧠 SHAP (Global)",
    "🟦 LIME (Local)",
    "🎯 Prédire un bien",
    "📊 Insights & Données"
])

# -------------------------------------------------------------------
# TAB 1 — Performance & Diagnostic
# -------------------------------------------------------------------
with tab1:
    st.header("📈 Performance du modèle")

    # Bandeau résumé
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE", f"{rmse:,.2f} €/m²")
    c2.metric("R²", f"{r2:.4f}")
    c3.metric("Taille Train", f"{n_train:,}")
    c4.metric("Taille Test", f"{n_test:,}")

    st.markdown("#### 🎯 Réel vs Prédit (échantillon)")

    df_perf = pd.DataFrame({
        "Réel": y_test.values[:500],
        "Prédit": y_pred[:500]
    })
    st.line_chart(df_perf)

    st.markdown("#### 📊 Scatter Réel vs Prédit")
    df_scatter = pd.DataFrame({
        "Réel": y_test,
        "Prédit": y_pred
    })
    fig_scatter = px.scatter(
        df_scatter.sample(min(10000, len(df_scatter)), random_state=42),
        x="Réel",
        y="Prédit",
        trendline="ols",
        opacity=0.4,
        labels={"Réel": "Prix réel (€/m²)", "Prédit": "Prix prédit (€/m²)"}
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("#### 📉 Distribution des erreurs")
    residuals = y_test - y_pred
    df_res = pd.DataFrame({"Résidu": residuals})
    fig_res = px.histogram(
        df_res,
        x="Résidu",
        nbins=60,
        marginal="box",
        labels={"Résidu": "Erreur (réel - prédit) en €/m²"}
    )
    st.plotly_chart(fig_res, use_container_width=True)

    st.markdown("#### 🏆 Importance des variables (XGBoost)")
    try:
        fi = pd.Series(model.feature_importances_, index=X_train.columns)
        fi = fi.sort_values(ascending=False).head(25)
        df_fi = fi.reset_index()
        df_fi.columns = ["Feature", "Importance"]

        fig_fi = px.bar(
            df_fi,
            x="Importance",
            y="Feature",
            orientation="h"
        )
        fig_fi.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_fi, use_container_width=True)
    except Exception as e:
        st.warning(f"Impossible de calculer l'importance des features : {e}")


# -------------------------------------------------------------------
# TAB 2 — SHAP (Global)
# -------------------------------------------------------------------
with tab2:
    st.header("🧠 SHAP — Importance globale")

    shap.initjs()

    # Pour éviter que ça rame, on prend un échantillon
    sample_size = min(500, len(X_test))
    sample = X_test.sample(sample_size, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    st.markdown("#### 📊 SHAP Summary Plot")
    fig1 = plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_values, sample, show=False)
    st.pyplot(fig1)

    st.markdown("#### 🏆 SHAP Feature Importance (bar)")
    fig2 = plt.figure(figsize=(10, 5))
    shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
    st.pyplot(fig2)

    # SHAP + Plotly (optionnel mais sympa)
    st.markdown("#### 🔍 SHAP moyen absolu (top 20)")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    df_shap_imp = pd.DataFrame({
        "Feature": sample.columns,
        "Mean |SHAP|": mean_abs_shap
    }).sort_values("Mean |SHAP|", ascending=False).head(20)

    fig_shap_bar = px.bar(
        df_shap_imp,
        x="Mean |SHAP|",
        y="Feature",
        orientation="h"
    )
    fig_shap_bar.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_shap_bar, use_container_width=True)


# -------------------------------------------------------------------
# TAB 3 — LIME (Local)
# -------------------------------------------------------------------
with tab3:
    st.header("🟦 LIME — Explication locale")

    idx = st.number_input(
        "Choisir un index dans X_test :",
        min_value=0,
        max_value=len(X_test) - 1,
        value=1000
    )

    row = X_test.iloc[int(idx)]
    pred_local = model.predict(row.values.reshape(1, -1))[0]

    st.write(f"### Prédiction : **{pred_local:,.2f} €/m²**")
    st.write(f"Valeur réelle : **{y_test.iloc[int(idx)]:,.2f} €/m²**")

    # LIME sur un sous-échantillon pour être rapide
    lime_explainer = LimeTabularExplainer(
        training_data=np.array(X_train.sample(min(5000, len(X_train)), random_state=42)),
        feature_names=X_train.columns,
        discretize_continuous=False,
        mode="regression",
        verbose=False
    )

    exp = lime_explainer.explain_instance(
        row.values,
        model.predict,
        num_features=10,
        num_samples=500
    )

    st.subheader("📋 Explication LIME (liste)")
    st.write(exp.as_list())

    st.subheader("📊 Explication LIME (barplot)")

    contribs = exp.as_list()
    df_lime = pd.DataFrame(contribs, columns=["Feature", "Impact"])
    df_lime["abs_impact"] = df_lime["Impact"].abs()
    df_lime = df_lime.sort_values("abs_impact", ascending=True)

    fig_lime = px.bar(
        df_lime,
        x="Impact",
        y="Feature",
        orientation="h"
    )
    st.plotly_chart(fig_lime, use_container_width=True)


# -------------------------------------------------------------------
# TAB 4 — Prédire un bien
# -------------------------------------------------------------------
with tab4:
    st.header("🎯 Prédire le prix d’un bien")

    st.markdown("Renseignez les caractéristiques principales du bien pour obtenir une estimation réaliste.")

    # -----------------------------
    # 1. Type de bien
    # -----------------------------
    type_bien = st.selectbox(
        "Type de bien",
        ["Appartement", "Maison"]
    )

    # -----------------------------
    # 2. Localisation
    # -----------------------------
    communes_uniques = sorted(X_test["code_commune"].astype(int).unique())

    code_commune_sel = st.selectbox(
        "Commune (code INSEE)",
        communes_uniques
    )

    # lookup dans X_test pour extraire infos associées
    exemple = X_test[X_test["code_commune"].astype(int) == code_commune_sel].iloc[0]

    code_postal = int(exemple["code_postal"])
    code_departement = int(exemple["code_departement"])
    quartier = exemple["quartier"] if "quartier" in X_test.columns else 0
    distance_paris = exemple["distance_paris"] if "distance_paris" in X_test.columns else 0

    st.write(f"📍 Code postal : **{code_postal}**")
    st.write(f"📍 Département : **{code_departement}**")

    # -----------------------------
    # 3. Caractéristiques générales
    # -----------------------------
    surface_bati = st.number_input("Surface habitable (m²)", min_value=5.0, max_value=500.0, value=exemple["surface_reelle_bati"])
    nb_pieces = st.number_input("Nombre de pièces principales", min_value=1.0, max_value=10.0, value=exemple["nombre_pieces_principales"])
    #nb_lots = st.number_input("Nombre de lots", min_value=0.0, max_value=50.0, value=float(exemple["nombre_lots"]))

    surface_terrain = 0
    if type_bien == "Maison":
        surface_terrain = st.number_input("Surface du terrain (m²)", min_value=0.0, max_value=3000.0, value=exemple.get("surface_terrain", 0))

    # -----------------------------
    # 4. Code type local automatique
    # -----------------------------
    code_type_local = 1 if type_bien == "Appartement" else 2

    st.write(f"🏷️ Code type local : **{code_type_local}**")

    # -----------------------------
    # 5. Construction du vecteur final
    # -----------------------------
    if st.button("🔮 Estimer le prix"):
        # créer input dans l’ordre EXACT des colonnes du modèle
        vecteur = []

        for col in X_test.columns:
            if col == "code_postal":
                vecteur.append(code_postal)
            elif col == "code_commune":
                vecteur.append(code_commune_sel)
            elif col == "code_departement":
                vecteur.append(code_departement)
            elif col == "quartier":
                vecteur.append(quartier)
            elif col == "distance_paris":
                vecteur.append(distance_paris)
            elif col == "surface_reelle_bati":
                vecteur.append(surface_bati)
            elif col == "surface_terrain":
                vecteur.append(surface_terrain)
            elif col == "nombre_pieces_principales":
                vecteur.append(nb_pieces)
            elif col == "nombre_lots":
                vecteur.append(nb_lots)
            elif col == "code_type_local":
                vecteur.append(code_type_local)
            else:
                # fallback pour les autres colonnes
                vecteur.append(exemple[col])

        vecteur = np.array(vecteur).reshape(1, -1)
        prediction = model.predict(vecteur)[0]

        st.success(f"💰 Prix estimé : **{prediction:,.2f} €/m²**")



# -------------------------------------------------------------------
# TAB 5 — Insights & Données
# -------------------------------------------------------------------
with tab5:
    st.header("📊 Insights & Exploration des données")

    st.markdown("#### Distribution du prix au m² (Test)")
    df_price = pd.DataFrame({"prix_m2": y_test})
    fig_price = px.histogram(
        df_price,
        x="prix_m2",
        nbins=60,
        labels={"prix_m2": "Prix au m² (€/m²)"},
        marginal="box"
    )
    st.plotly_chart(fig_price, use_container_width=True)

    # Si certaines variables clés existent, on les met en avant
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    col_a, col_b = st.columns(2)

    with col_a:
        if "surface_reelle_bati" in numeric_cols:
            st.markdown("#### Distribution de la surface réelle bâtie")
            fig_surf = px.histogram(
                X_train,
                x="surface_reelle_bati",
                nbins=60,
                labels={"surface_reelle_bati": "Surface réelle bâtie (m²)"}
            )
            st.plotly_chart(fig_surf, use_container_width=True)

    with col_b:
        if "distance_paris" in numeric_cols:
            st.markdown("#### Distribution de la distance à Paris")
            fig_dist = px.histogram(
                X_train,
                x="distance_paris",
                nbins=60,
                labels={"distance_paris": "Distance (degré approx.)"}
            )
            st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("#### 🔗 Heatmap de corrélation (features numériques)")

    # Corrélation sur un sous-échantillon pour éviter les gros calculs
    num_cols = X_train.select_dtypes(include=[np.number]).columns
    sample_corr = X_train[num_cols].sample(min(5000, len(X_train)), random_state=42)
    corr = sample_corr.corr()

    fig_corr = px.imshow(
        corr,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        origin="lower"
    )
    st.plotly_chart(fig_corr, use_container_width=True)
