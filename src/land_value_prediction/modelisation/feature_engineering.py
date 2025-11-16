import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
import category_encoders as ce

# 👉 Import correct
from modelisation_prix import run_preprocessing


print("=" * 80)
print("ÉTAPE 2 : FEATURE ENGINEERING")
print("=" * 80)


# =============================================================================
# 1. Chargement des données via modelisation_prix.py
# =============================================================================

(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    numeric_vars,
    categorical_vars
) = run_preprocessing()

print("\n=== Données chargées depuis modelisation_prix.py ===")
print(f"X_train : {X_train.shape}")
print(f"X_val   : {X_val.shape}")
print(f"X_test  : {X_test.shape}")

# =====================================================================
# SUPPRESSION DES VARIABLES QUI CRÉENT DU LEAKAGE (TRÈS IMPORTANT)
# =====================================================================

cols_to_remove_leakage = [
    "prix_median_m2",
    "ecart_prix_median_pct",
]

print("\n🧹 Suppression des variables leakage :", cols_to_remove_leakage)

for col in cols_to_remove_leakage:
    for df_name, df in zip(
        ["X_train", "X_val", "X_test"],
        [X_train, X_val, X_test]
    ):
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            print(f"   ✓ {col} supprimé de {df_name}")

# Vérification
print("\nContrôle : colonnes restantes liées à prix_median*")
print([c for c in X_train.columns if "prix_median" in c])


# =============================================================================
# 2. Fonction de création des features dérivées
# =============================================================================

def create_features(df):

    df_feat = df.copy()

    df_feat["surface_par_piece"] = (
        df_feat["surface_reelle_bati"] / df_feat["nombre_pieces_principales"]
    ).replace([np.inf, -np.inf], 0).fillna(0)

    df_feat["a_terrain"] = (df_feat["surface_terrain"] > 0).astype(int)

    df_feat["ratio_terrain_bati"] = (
        df_feat["surface_terrain"] / df_feat["surface_reelle_bati"]
    ).replace([np.inf, -np.inf], 0).fillna(0)

    df_feat["log_surface_bati"] = np.log1p(df_feat["surface_reelle_bati"])
    df_feat["log_surface_terrain"] = np.log1p(df_feat["surface_terrain"])
    df_feat["densite_lots"] = np.log1p(df_feat["nombre_lots"])

    df_feat["mois_sin"] = np.sin(2 * np.pi * df_feat["mois"] / 12)
    df_feat["mois_cos"] = np.cos(2 * np.pi * df_feat["mois"] / 12)

    df_feat["annees_depuis_debut"] = df_feat["annee"] - df_feat["annee"].min()

    paris_lat, paris_lon = 48.8566, 2.3522

    df_feat["distance_paris"] = np.sqrt(
        (df_feat["latitude"] - paris_lat)**2 +
        (df_feat["longitude"] - paris_lon)**2
    )

    df_feat["nord_paris"] = (df_feat["latitude"] > paris_lat).astype(int)
    df_feat["est_paris"] = (df_feat["longitude"] > paris_lon).astype(int)

    df_feat["surface_x_type"] = (
        df_feat["surface_reelle_bati"] * df_feat["code_type_local"]
    )

    return df_feat


# =============================================================================
# 3. Application des features dérivées
# =============================================================================

X_train_feat = create_features(X_train)
X_val_feat = create_features(X_val)
X_test_feat = create_features(X_test)


# =============================================================================
# 4. Encodage catégoriel
# =============================================================================

low_cardinality = ["nature_mutation", "type_local"]
high_cardinality = ["quartier", "quartier_detaille"]

# ---- OneHotEncoder ----
ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
ohe.fit(X_train_feat[low_cardinality])

train_ohe = pd.DataFrame(
    ohe.transform(X_train_feat[low_cardinality]),
    columns=ohe.get_feature_names_out(low_cardinality),
    index=X_train_feat.index
)

val_ohe = pd.DataFrame(
    ohe.transform(X_val_feat[low_cardinality]),
    columns=ohe.get_feature_names_out(low_cardinality),
    index=X_val_feat.index
)

test_ohe = pd.DataFrame(
    ohe.transform(X_test_feat[low_cardinality]),
    columns=ohe.get_feature_names_out(low_cardinality),
    index=X_test_feat.index
)

# ---- Target Encoding ----
target_encoder = ce.TargetEncoder(cols=high_cardinality)
target_encoder.fit(X_train_feat[high_cardinality], y_train)

train_target = target_encoder.transform(X_train_feat[high_cardinality])
val_target = target_encoder.transform(X_val_feat[high_cardinality])
test_target = target_encoder.transform(X_test_feat[high_cardinality])

cols_leak = [c for c in X_train_feat.columns if "prix_median" in c]
print("⚠️ Colonnes leakage encore présentes :", cols_leak)


# =============================================================================
# 5. Assemblage final
# =============================================================================

cat_vars = low_cardinality + high_cardinality

X_train_num = X_train_feat.drop(columns=cat_vars, errors="ignore")
X_val_num = X_val_feat.drop(columns=cat_vars, errors="ignore")
X_test_num = X_test_feat.drop(columns=cat_vars, errors="ignore")

X_train_final = pd.concat([X_train_num, train_ohe, train_target], axis=1)
X_val_final = pd.concat([X_val_num, val_ohe, val_target], axis=1)
X_test_final = pd.concat([X_test_num, test_ohe, test_target], axis=1)

print("\n=== Assemblage terminé ===")
print(f"Train final : {X_train_final.shape}")
print(f"Val final   : {X_val_final.shape}")
print(f"Test final  : {X_test_final.shape}")


def run_feature_engineering():
    return X_train_final, X_val_final, X_test_final, y_train, y_val, y_test
