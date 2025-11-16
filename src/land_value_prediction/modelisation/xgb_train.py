import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

# -----------------------------------------------------------------------------
# 1. IMPORT DES DONNÉES (depuis feature_engineering.py)
# -----------------------------------------------------------------------------

from feature_engineering import (
    X_train_final, X_val_final, X_test_final,
    y_train, y_val, y_test
)

print("\n" + "=" * 80)
print("⚡️ XGBOOST — ENTRAÎNEMENT & OPTIMISATION")
print("=" * 80)

print("\nDonnées chargées :")
print(f"Train : {X_train_final.shape}")
print(f"Val   : {X_val_final.shape}")
print(f"Test  : {X_test_final.shape}")

# -----------------------------------------------------------------------------
# 2. MODELE BASELINE
# -----------------------------------------------------------------------------

print("\n➡️ Entraînement du modèle baseline...")

baseline = XGBRegressor(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    tree_method="hist",
    eval_metric="rmse"
)

baseline.fit(X_train_final, y_train)

# Évaluation
def eval_model(model, X, y):
    preds = model.predict(X)
    rmse = np.sqrt(mean_squared_error(y, preds))
    r2 = r2_score(y, preds)
    return rmse, r2

rmse_train, r2_train = eval_model(baseline, X_train_final, y_train)
rmse_val, r2_val = eval_model(baseline, X_val_final, y_val)

print("\n📊 PERFORMANCE BASELINE")
print("--------------------------------")
print(f"Train RMSE : {rmse_train:,.2f}")
print(f"Val   RMSE : {rmse_val:,.2f}")
print(f"Train R²   : {r2_train:.4f}")
print(f"Val   R²   : {r2_val:.4f}")

# -----------------------------------------------------------------------------
# 3. HYPERPARAMETER TUNING (RandomizedSearchCV)
# -----------------------------------------------------------------------------
print("\n➡️ Optimisation des hyperparamètres (Random Search 15 itérations)...")

param_distributions = {
    "n_estimators": [300, 500, 800],
    "max_depth": [4, 6, 8],
    "learning_rate": [0.01, 0.03, 0.05],
    "subsample": [0.6, 0.8, 1.0],
}

# Nombre d'itérations pour gagner du temps
N_ITER = 15

# Cross validation manuelle pour afficher les folds
kf = KFold(n_splits=3, shuffle=True, random_state=42)

# Fonction pour évaluer un set d'hyperparamètres
def evaluate_params(params, iteration):
    print(f"\n🔎 Itération {iteration}/{N_ITER}")
    print(f"Paramètres testés : {params}")

    fold_rmse = []

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train_final)):
        X_tr, X_va = X_train_final.iloc[train_idx], X_train_final.iloc[val_idx]
        y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]

        model = XGBRegressor(
            **params,
            tree_method="hist",
            eval_metric="rmse",
            random_state=42
        )

        model.fit(X_tr, y_tr)

        preds = model.predict(X_va)
        rmse = np.sqrt(mean_squared_error(y_va, preds))
        fold_rmse.append(rmse)

        print(f"   Fold {fold_idx+1}/3 — RMSE = {rmse:,.2f}")

    avg_rmse = np.mean(fold_rmse)
    print(f"➡️  RMSE moyen : {avg_rmse:,.2f}")

    return avg_rmse


# Génération aléatoire des jeux d’hyperparamètres
param_list = []
for _ in range(N_ITER):
    params = {k: np.random.choice(v) for k, v in param_distributions.items()}
    param_list.append(params)

# On garde celui qui minimise le RMSE
best_params = None
best_rmse = float("inf")

for i, params in enumerate(param_list, start=1):
    rmse = evaluate_params(params, i)

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = params

print("\n🎯 Meilleurs paramètres trouvés :")
print(best_params)
print(f"RMSE moyen : {best_rmse:,.2f}")

# Entraînement final du modèle avec les meilleurs paramètres
best_model = XGBRegressor(
    **best_params,
    tree_method="hist",
    eval_metric="rmse",
    random_state=42
)

best_model.fit(
    X_train_final, y_train,
    eval_set=[(X_train_final, y_train), (X_val_final, y_val)],
    verbose=False
)

# -----------------------------------------------------------------------------
# 4. EVALUATION DU MODELE FINAL
# -----------------------------------------------------------------------------

rmse_train, r2_train = eval_model(best_model, X_train_final, y_train)
rmse_val, r2_val = eval_model(best_model, X_val_final, y_val)
rmse_test, r2_test = eval_model(best_model, X_test_final, y_test)

print("\n📊 PERFORMANCE FINALE XGBOOST")
print("--------------------------------")
print(f"Train RMSE : {rmse_train:,.2f}")
print(f"Val   RMSE : {rmse_val:,.2f}")
print(f"Test  RMSE : {rmse_test:,.2f}")
print("--------------------------------")
print(f"Train R²   : {r2_train:.4f}")
print(f"Val   R²   : {r2_val:.4f}")
print(f"Test  R²   : {r2_test:.4f}")

# -----------------------------------------------------------------------------
# 5. SAUVEGARDE DU MODELE
# -----------------------------------------------------------------------------

os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/xgb_model.pkl")

print("\n💾 Modèle sauvegardé : models/xgb_model.pkl")

# -----------------------------------------------------------------------------
# 6. COURBE D’APPRENTISSAGE
# -----------------------------------------------------------------------------

print("\n📈 Génération de la learning curve...")

results = best_model.evals_result() if hasattr(best_model, "evals_result") else None

if results:
    train_rmse = results["validation_0"]["rmse"]
    val_rmse = results["validation_1"]["rmse"]

    plt.figure(figsize=(10, 5))
    plt.plot(train_rmse, label="Train RMSE")
    plt.plot(val_rmse, label="Validation RMSE")
    plt.xlabel("Iterations")
    plt.ylabel("RMSE")
    plt.title("Learning Curve XGBoost")
    plt.legend()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/xgb_learning_curve.png", dpi=300)
    print("📁 Courbe sauvegardée : plots/xgb_learning_curve.png")
else:
    print("⚠️ evals_result() non disponible (normal avec RandomSearchCV)")

print("\n✨ FIN — Modèle XGBoost prêt pour interprétabilité")
