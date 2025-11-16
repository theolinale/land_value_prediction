# modelisation_prix.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def run_preprocessing(path="/Users/theo/PycharmProjects/land_value_prediction/data/df_vf_idf_clean.csv"):

    print("=" * 80)
    print("ÉTAPE 1 : PRÉPARATION DES DONNÉES")
    print("=" * 80)

    # ----------------------------------------------------------------------------
    # 1. Lecture du fichier
    # ----------------------------------------------------------------------------
    df = pd.read_csv(path)
    print(f"📌 Nombre total d'observations : {len(df):,}")

    # ----------------------------------------------------------------------------
    # 2. Outliers sur prix_m2
    # ----------------------------------------------------------------------------
    Q1, Q3 = df['prix_m2'].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    lower, upper = Q1 - 3 * IQR, Q3 + 3 * IQR

    df = df[(df['prix_m2'] >= lower) & (df['prix_m2'] <= upper)]
    print(f"✓ Observations après suppression des outliers : {len(df):,}")

    # ----------------------------------------------------------------------------
    # 3. Gestion des NA
    # ----------------------------------------------------------------------------
    df["surface_terrain"] = df["surface_terrain"].fillna(0)
    df = df.dropna(subset=["longitude", "latitude"])
    print(f"✓ Observations après nettoyage NA : {len(df):,}")

    # ----------------------------------------------------------------------------
    # 4. Variables
    # ----------------------------------------------------------------------------
    vars_to_exclude = [
        "date_mutation", "valeur_fonciere", "adresse_nom_voie",
        "nom_commune", "prix_m2", "ecart_prix_median_pct"
    ]
    df = df.drop(columns=["prix_median_m2", "ecart_prix_median_pct"], errors="ignore")

    numeric_vars = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_vars = [v for v in numeric_vars if v not in vars_to_exclude]

    categorical_vars = df.select_dtypes(include=["object"]).columns.tolist()
    categorical_vars = [c for c in categorical_vars if c not in vars_to_exclude]

    # ----------------------------------------------------------------------------
    # 5. Séparation X / y
    # ----------------------------------------------------------------------------
    X = df.drop(columns=vars_to_exclude, errors="ignore")

    y = df["prix_m2"]

    # ----------------------------------------------------------------------------
    # 6. Decoupage Train / Val / Test
    # ----------------------------------------------------------------------------
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )

    print("✓ Découpage terminé.")
    print(f"  Train      : {len(X_train):,}")
    print(f"  Validation : {len(X_val):,}")
    print(f"  Test       : {len(X_test):,}")

    # ----------------------------------------------------------------------------
    # 7. Retour
    # ----------------------------------------------------------------------------
    return X_train, X_val, X_test, y_train, y_val, y_test, numeric_vars, categorical_vars

