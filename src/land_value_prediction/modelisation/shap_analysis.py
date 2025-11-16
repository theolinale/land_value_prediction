import os
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Charger les données transformées
from feature_engineering import (
    X_train_final, X_val_final, X_test_final,
    y_train, y_val, y_test
)

print("\n" + "=" * 80)
print("🔍 ANALYSE SHAP — INTERPRÉTATION XGBOOST")
print("=" * 80)

print("\nDonnées chargées :")
print(f"Train : {X_train_final.shape}")
print(f"Val   : {X_val_final.shape}")
print(f"Test  : {X_test_final.shape}")

# -----------------------------------------------------------------------------
# 1. Charger modèle
# -----------------------------------------------------------------------------

model_path = "models/xgb_model.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError("❌ Lance d'abord xgb_train.py pour entraîner le modèle.")

print(f"\n📦 Chargement du modèle : {model_path}")
model = joblib.load(model_path)

# -----------------------------------------------------------------------------
# 2. Préparation des explications SHAP
# -----------------------------------------------------------------------------

print("\n➡️ Initialisation du TreeExplainer...")
explainer = shap.TreeExplainer(model.get_booster())

# SHAP prend un échantillon pour aller plus vite
N_SAMPLE = 20000
idx = np.random.choice(len(X_train_final), size=N_SAMPLE, replace=False)
X_sample = X_train_final.iloc[idx]

print(f"   ✓ SHAP sera calculé sur un échantillon de {N_SAMPLE:,} lignes.")

# -----------------------------------------------------------------------------
# 3. Calcul des valeurs SHAP
# -----------------------------------------------------------------------------

print("\n➡️ Calcul des valeurs SHAP (peut prendre 1–2 minutes)...")
shap_values = explainer.shap_values(X_sample)
expected_value = explainer.expected_value

print("   ✓ SHAP calculé.")

# -----------------------------------------------------------------------------
# 4. Visualisation — summary plot (global)
# -----------------------------------------------------------------------------

os.makedirs("plots", exist_ok=True)

print("\n➡️ Génération du SHAP summary plot global...")
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_sample, show=False)
plt.tight_layout()
plt.savefig("plots/shap_summary_plot.png", dpi=300)
plt.close()
print("   📈 shap_summary_plot.png sauvegardé.")

# -----------------------------------------------------------------------------
# 5. Barplot SHAP (importance globale des features)
# -----------------------------------------------------------------------------

print("\n➡️ Génération du SHAP feature importance barplot...")
plt.figure(figsize=(10, 7))
shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig("plots/shap_importance_barplot.png", dpi=300)
plt.close()
print("   📊 shap_importance_barplot.png sauvegardé.")

# -----------------------------------------------------------------------------
# 6. Exemple d’explication locale sur un bien immobilier
# -----------------------------------------------------------------------------

SAMPLE_ID = 1234
if SAMPLE_ID >= len(X_test_final):
    SAMPLE_ID = 0

x_single = X_test_final.iloc[[SAMPLE_ID]]

print(f"\n➡️ Explication locale pour une maison (ID test = {SAMPLE_ID})...")
shap_single = explainer.shap_values(x_single)

# Force plot (SHAP local) — version PNG sans initjs()
force_plot = shap.force_plot(
    expected_value,
    shap_single,
    x_single,
    matplotlib=True,
    show=False
)
plt.savefig("plots/shap_force_plot_example.png", dpi=300, bbox_inches="tight")
plt.close()


print("   🎯 shap_force_plot_example.png sauvegardé.")

print("\n✨ Analyse SHAP terminée.")
print("=" * 80)
