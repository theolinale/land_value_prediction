import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor

# On récupère les données et les features depuis le pipeline
from feature_engineering import (
    X_train_final, X_val_final, X_test_final,
    y_train, y_val, y_test
)

print("\n" + "=" * 80)
print("🔍 INTERPRÉTATION XGBOOST — FEATURE IMPORTANCE")
print("=" * 80)

print("\nDonnées chargées :")
print(f"Train : {X_train_final.shape}")
print(f"Val   : {X_val_final.shape}")
print(f"Test  : {X_test_final.shape}")

# -----------------------------------------------------------------------------
# 1. Chargement du modèle entraîné
# -----------------------------------------------------------------------------

model_path = "models/xgb_model.pkl"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"❌ Modèle introuvable : {model_path} — lance xgb_train.py d'abord.")

print(f"\n📦 Chargement du modèle : {model_path}")
best_model: XGBRegressor = joblib.load(model_path)

booster = best_model.get_booster()
feature_names = list(X_train_final.columns)

# -----------------------------------------------------------------------------
# 2. Récupération des importances XGBoost
# -----------------------------------------------------------------------------
# Types possibles : "weight", "gain", "cover", "total_gain", "total_cover"

print("\n➡️ Extraction des importances des features...")

def get_importance_df(booster, feature_names):
    # XGBoost indexe les features comme 'f0', 'f1', 'f2', ...
    fmap = {f"f{i}": name for i, name in enumerate(feature_names)}

    def importance_to_series(importance_dict):
        # Map 'f0' -> vrai nom de feature puis remplir 0 pour celles non présentes
        s = pd.Series({fmap.get(k, k): v for k, v in importance_dict.items()})
        return s

    imp_gain = importance_to_series(booster.get_score(importance_type="gain"))
    imp_weight = importance_to_series(booster.get_score(importance_type="weight"))
    imp_cover = importance_to_series(booster.get_score(importance_type="cover"))

    # On met tout dans un DataFrame
    imp_df = pd.concat(
        [imp_gain.rename("gain"),
         imp_weight.rename("weight"),
         imp_cover.rename("cover")],
        axis=1
    ).fillna(0)

    # Normalisation en pourcentage pour le gain
    if imp_df["gain"].sum() > 0:
        imp_df["gain_pct"] = 100 * imp_df["gain"] / imp_df["gain"].sum()
    else:
        imp_df["gain_pct"] = 0

    return imp_df.sort_values("gain", ascending=False)


importance_df = get_importance_df(booster, feature_names)

print("\n📊 Top 15 features par gain :")
print(importance_df.head(15).round(4))

# -----------------------------------------------------------------------------
# 3. Sauvegarde des importances
# -----------------------------------------------------------------------------

os.makedirs("results", exist_ok=True)
importance_path = "results/xgb_feature_importance.csv"
importance_df.to_csv(importance_path, index=True)

print(f"\n💾 Importances sauvegardées dans : {importance_path}")

# -----------------------------------------------------------------------------
# 4. Visualisation — Barplot des top features
# -----------------------------------------------------------------------------

os.makedirs("plots", exist_ok=True)

TOP_N = 20
top_imp = importance_df.head(TOP_N)

plt.figure(figsize=(10, 6))
plt.barh(top_imp.index[::-1], top_imp["gain_pct"][::-1])
plt.xlabel("Importance (gain %)")
plt.title(f"Top {TOP_N} features — XGBoost (gain)")
plt.tight_layout()
plot_path = "plots/xgb_feature_importance_gain.png"
plt.savefig(plot_path, dpi=300)
plt.close()

print(f"📈 Graphique sauvegardé : {plot_path}")

print("\n✨ Fin de l'analyse des feature importances.")
print("=" * 80)
