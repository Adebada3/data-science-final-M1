import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from sklearn.inspection import permutation_importance
import os

os.makedirs("results", exist_ok=True)

# ── FEATURE IMPORTANCE NATIVE (Random Forest / XGBoost) ──
def plot_feature_importance(model_pipeline, model_name, feature_names_num, feature_names_cat=[]):
    clf = model_pipeline.named_steps['clf']
    
    # Récupérer les noms de features après OHE
    try:
        ohe = model_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['ohe']
        cat_feature_names = ohe.get_feature_names_out(feature_names_cat).tolist()
    except:
        cat_feature_names = []
    
    all_feature_names = feature_names_num + cat_feature_names
    importances = clf.feature_importances_
    
    # Tronquer si nécessaire
    n = min(len(importances), len(all_feature_names))
    importances = importances[:n]
    all_feature_names = all_feature_names[:n]
    
    # Top 15
    indices = np.argsort(importances)[::-1][:15]
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(indices)),
            importances[indices],
            color='steelblue', edgecolor='white')
    plt.xticks(range(len(indices)),
               [all_feature_names[i] for i in indices],
               rotation=45, ha='right', fontsize=10)
    plt.title(f"Feature Importance — {model_name}", fontsize=13, fontweight='bold')
    plt.ylabel("Importance")
    plt.tight_layout()
    plt.savefig(f"results/feature_importance_{model_name.replace(' ', '_')}.png", dpi=150)
    plt.show()
    print(f"✅ Feature importance sauvegardée pour {model_name}")

# ── PERMUTATION IMPORTANCE (model-agnostic) ──
def plot_permutation_importance(model, X_test, y_test, model_name,
                                 is_mlp=False, preprocessor=None):
    print(f"Calcul permutation importance pour {model_name}...")
    
    if is_mlp:
        from sklearn.base import BaseEstimator, ClassifierMixin
        import numpy as np

        class KerasWrapper(BaseEstimator, ClassifierMixin):
            def __init__(self, keras_model, preprocessor):
                self.keras_model = keras_model
                self.preprocessor = preprocessor
            def fit(self, X, y): return self
            def predict(self, X):
                X_proc = self.preprocessor.transform(X)
                proba = self.keras_model.predict(X_proc, verbose=0).flatten()
                return (proba >= 0.5).astype(int)
            def score(self, X, y):
                from sklearn.metrics import accuracy_score
                return accuracy_score(y, self.predict(X))

        wrapped = KerasWrapper(model, preprocessor)
        result = permutation_importance(
            wrapped, X_test, y_test,
            n_repeats=10, random_state=42, n_jobs=-1, scoring='f1'
        )
        feature_names = X_test.columns.tolist()
    else:
        result = permutation_importance(
            model, X_test, y_test,
            n_repeats=10, random_state=42, n_jobs=-1, scoring='f1'
        )
        feature_names = X_test.columns.tolist()
    
    # Top 15
    sorted_idx = result.importances_mean.argsort()[::-1][:15]
    
    plt.figure(figsize=(10, 6))
    plt.boxplot(
        result.importances[sorted_idx].T,
        vert=False,
        labels=[feature_names[i] for i in sorted_idx],
        patch_artist=True
    )
    plt.title(f"Permutation Importance — {model_name}", fontsize=13, fontweight='bold')
    plt.xlabel("Diminution du F1-Score")
    plt.tight_layout()
    plt.savefig(f"results/permutation_importance_{model_name.replace(' ', '_')}.png", dpi=150)
    plt.show()
    print(f"✅ Permutation importance sauvegardée pour {model_name}")

# ── SHAP (sur le meilleur modèle) ──
def plot_shap(model_pipeline, X_test, model_name="best_model"):
    print(f"Calcul SHAP pour {model_name}...")
    
    clf = model_pipeline.named_steps['clf']
    preprocessor = model_pipeline.named_steps['preprocessor']
    X_test_proc = preprocessor.transform(X_test)
    
    # Noms de features
    try:
        num_names = preprocessor.transformers_[0][2]
        ohe = preprocessor.named_transformers_['cat'].named_steps['ohe']
        cat_names = ohe.get_feature_names_out(
            preprocessor.transformers_[1][2]
        ).tolist()
        feature_names = list(num_names) + cat_names
    except:
        feature_names = [f"feature_{i}" for i in range(X_test_proc.shape[1])]
    
    # Échantillon (500 suffisent pour SHAP)
    sample_size = min(500, X_test_proc.shape[0])
    X_sample = X_test_proc[:sample_size]
    
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer.shap_values(X_sample)
    
    # Si classification binaire, prendre classe 1
    if isinstance(shap_values, list):
        sv = shap_values[1]
    else:
        sv = shap_values
    
    # Summary plot (beeswarm)
    plt.figure()
    shap.summary_plot(sv, X_sample,
                      feature_names=feature_names,
                      show=False, max_display=15)
    plt.title(f"SHAP Summary — {model_name}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"results/shap_summary_{model_name}.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    # Bar plot (importance globale)
    plt.figure()
    shap.summary_plot(sv, X_sample,
                      feature_names=feature_names,
                      plot_type='bar', show=False, max_display=15)
    plt.title(f"SHAP Importance Globale — {model_name}", fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"results/shap_bar_{model_name}.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"✅ SHAP sauvegardé pour {model_name}")