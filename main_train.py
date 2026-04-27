import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data_preprocessing import load_and_prepare
from src.train_models import train_logistic, train_random_forest, train_xgboost, train_mlp
from src.evaluate_models import (
    evaluate_model, compare_all_models,
    plot_confusion_matrices, plot_roc_curves, plot_metrics_comparison
)
from src.explain_models import plot_feature_importance, plot_permutation_importance, plot_shap

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("=" * 50)
print("  MAINTENANCE PRÉDICTIVE — ENTRAÎNEMENT COMPLET")
print("=" * 50)

# ── 1. CHARGEMENT ET PRÉPARATION ──
print("\n📂 Chargement des données...")
X_train, X_test, y_train, y_test, preprocessor, num_cols, cat_cols = load_and_prepare()

# ── 2. ENTRAÎNEMENT DES 4 MODÈLES ──
print("\n🤖 Entraînement des modèles...\n")

from sklearn.base import clone

lr_model  = train_logistic(X_train, y_train, clone(preprocessor))
rf_model  = train_random_forest(X_train, y_train, clone(preprocessor))
xgb_model = train_xgboost(X_train, y_train, clone(preprocessor))
mlp_model, prep_mlp = train_mlp(X_train, y_train, preprocessor)

# ── 3. ÉVALUATION ──
print("\n📊 Évaluation des modèles...\n")

results  = []
cms      = {}
probas   = {}

# Logistic Regression
m, y_pred, y_proba = evaluate_model("Logistic Regression", lr_model, X_test, y_test)
results.append(m)
cms["Logistic Regression"]   = confusion_matrix(y_test, y_pred)
probas["Logistic Regression"] = y_proba

# Random Forest
m, y_pred, y_proba = evaluate_model("Random Forest", rf_model, X_test, y_test)
results.append(m)
cms["Random Forest"]   = confusion_matrix(y_test, y_pred)
probas["Random Forest"] = y_proba

# XGBoost
m, y_pred, y_proba = evaluate_model("XGBoost", xgb_model, X_test, y_test)
results.append(m)
cms["XGBoost"]   = confusion_matrix(y_test, y_pred)
probas["XGBoost"] = y_proba

# MLP
m, y_pred, y_proba = evaluate_model("MLP (Deep Learning)", mlp_model, X_test, y_test,
                                     is_mlp=True, preprocessor=prep_mlp)
results.append(m)
cms["MLP (Deep Learning)"]   = confusion_matrix(y_test, y_pred)
probas["MLP (Deep Learning)"] = y_proba

# ── 4. COMPARAISON ──
print("\n📈 Génération des graphiques comparatifs...\n")
df_results = compare_all_models(results)
plot_confusion_matrices(cms)
plot_roc_curves(probas, y_test)
plot_metrics_comparison(df_results)

# ── 5. INTERPRÉTABILITÉ ──
print("\n🔍 Analyse d'interprétabilité...\n")

# Feature importance (RF et XGBoost)
plot_feature_importance(rf_model,  "Random Forest", num_cols, cat_cols)
plot_feature_importance(xgb_model, "XGBoost",       num_cols, cat_cols)

# Permutation importance (sur XGBoost)
plot_permutation_importance(xgb_model, X_test, y_test, "XGBoost")

# SHAP (sur XGBoost = meilleur modèle attendu)
plot_shap(xgb_model, X_test, "XGBoost")

# ── 6. SAUVEGARDE DES MODÈLES ──
print("\n💾 Sauvegarde des modèles...\n")

joblib.dump(lr_model,  "models/logistic_regression.pkl")
joblib.dump(rf_model,  "models/random_forest.pkl")
joblib.dump(xgb_model, "models/gradient_boosting.pkl")
joblib.dump(xgb_model, "models/best_model.pkl")
joblib.dump(prep_mlp,  "models/preprocessor_mlp.pkl")
mlp_model.save("models/mlp_model.keras")

print("✅ Tous les modèles sauvegardés dans models/")
print("\n🎉 ENTRAÎNEMENT COMPLET TERMINÉ !")
print("=" * 50)