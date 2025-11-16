"""
LIME — Interprétation locale du modèle XGBoost
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
from lime.lime_tabular import LimeTabularExplainer

# ---------------------------------------------
# 1. Charger les données depuis feature_engineering.py
# ---------------------------------------------
from feature_engineering import (
    X_train_final, X_val_final, X_test_final,
    y_train, y_val, y_test
)

print("=" * 80)
print("🔍 ANALYSE LIME — INTERPRÉTATION LOCALE")
print("=" * 80)

print("\nDonnées chargées :")
print("Train :", X_train_final.shape)
print("Val   :", X_val_final.shape)
print("Test  :", X_test_final.shape)

# ---------------------------------------------
# 2. Charger le modèle
# ---------------------------------------------
model_path = "models/xgb_model.pkl"
print(f"\n📦 Chargement du modèle : {model_path}")

with open(model_path, "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------
# 3. Initialiser LIME (sans discrétisation)
# ---------------------------------------------

explainer = LimeTabularExplainer(
    training_data=np.array(X_train_final),
    feature_names=X_train_final.columns.tolist(),
    class_names=["prix_m2"],
    mode="regression",
    verbose=False,
    discretize_continuous=False  # 🔥 FIX ICI
)

# ---------------------------------------------
# 4. Sélection de l'observation à expliquer
# ---------------------------------------------

idx = 1234  # tu peux changer l'ID si tu veux
print(f"\n➡️ Explication locale pour l'observation test {idx}")

x = X_test_final.iloc[idx]
x_np = x.values.reshape(1, -1)

prediction = model.predict(x_np)[0]
real_value = y_test.iloc[idx]

print(f"   ✓ Prédiction du modèle : {prediction:.2f} €/m²")
print(f"   ✓ Valeur réelle        : {real_value:.2f} €/m²")

# ---------------------------------------------
# 5. Calcul LIME
# ---------------------------------------------

exp = explainer.explain_instance(
    data_row=x.values,
    predict_fn=model.predict,
    num_features=10
)

# ---------------------------------------------
# 6. Sauvegarde du graphique
# ---------------------------------------------

os.makedirs("plots", exist_ok=True)

fig = exp.as_pyplot_figure()
fig.set_figwidth(10)
fig.set_figheight(6)
plt.tight_layout()

output_path = "plots/lime_local_plot.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\n📊 Graphique LIME sauvegardé : {output_path}")

print("\n=== FIN — ANALYSE LIME ===")
