import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from xgboost import XGBClassifier
import joblib
import os

os.makedirs("results", exist_ok=True)

def run_cross_validation():
    from src.data_preprocessing import load_and_prepare
    
    print("="*55)
    print("  CROSS-VALIDATION — 5 FOLDS STRATIFIÉS")
    print("="*55)
    
    # Chargement des données
    X_train, X_test, y_train, y_test, preprocessor, num_cols, cat_cols = load_and_prepare()
    
    # On utilise TOUT le dataset (train + test) pour la CV
    import pandas as pd
    df_full = pd.read_csv("data/predictive_maintenance_v3.csv")
    TARGET = 'failure_within_24h'
    drop_cols = ['timestamp', 'machine_id', 'failure_type', 'rul_hours', 'estimated_repair_cost']
    drop_cols = [c for c in drop_cols if c in df_full.columns]
    X_full = df_full.drop(columns=[TARGET] + drop_cols)
    y_full = df_full[TARGET]
    
    # StratifiedKFold — preserve le ratio de classes dans chaque fold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Définition des modèles
    neg = (y_full == 0).sum()
    pos = (y_full == 1).sum()
    spw = neg / pos
    
    models = {
        "Logistic Regression": Pipeline([
            ('preprocessor', clone(preprocessor)),
            ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ('preprocessor', clone(preprocessor)),
            ('clf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1))
        ]),
        "XGBoost": Pipeline([
            ('preprocessor', clone(preprocessor)),
            ('clf', XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6,
                                   scale_pos_weight=spw, random_state=42,
                                   eval_metric='logloss', verbosity=0))
        ]),
        "MLP (Deep Learning)": Pipeline([
            ('preprocessor', clone(preprocessor)),
            ('clf', MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu',
                                   solver='adam', learning_rate_init=0.001,
                                   max_iter=50, early_stopping=True,
                                   validation_fraction=0.15, n_iter_no_change=5,
                                   random_state=42, verbose=False))
        ])
    }
    
    # Métriques à calculer
    scoring = {
        'accuracy':  'accuracy',
        'precision': 'precision',
        'recall':    'recall',
        'f1':        'f1',
        'roc_auc':   'roc_auc'
    }
    
    all_results = {}
    summary_rows = []
    
    for name, model in models.items():
        print(f"\n Cross-validation — {name}...")
        
        cv_results = cross_validate(
            model, X_full, y_full,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )
        
        all_results[name] = cv_results
        
        row = {
            'Modèle': name,
            'Accuracy (moy)':   round(cv_results['test_accuracy'].mean(), 4),
            'Accuracy (std)':   round(cv_results['test_accuracy'].std(), 4),
            'Precision (moy)':  round(cv_results['test_precision'].mean(), 4),
            'Precision (std)':  round(cv_results['test_precision'].std(), 4),
            'Recall (moy)':     round(cv_results['test_recall'].mean(), 4),
            'Recall (std)':     round(cv_results['test_recall'].std(), 4),
            'F1 (moy)':         round(cv_results['test_f1'].mean(), 4),
            'F1 (std)':         round(cv_results['test_f1'].std(), 4),
            'ROC-AUC (moy)':    round(cv_results['test_roc_auc'].mean(), 4),
            'ROC-AUC (std)':    round(cv_results['test_roc_auc'].std(), 4),
        }
        summary_rows.append(row)
        
        print(f"  Accuracy  : {row['Accuracy (moy)']:.4f} ± {row['Accuracy (std)']:.4f}")
        print(f"  Precision : {row['Precision (moy)']:.4f} ± {row['Precision (std)']:.4f}")
        print(f"  Recall    : {row['Recall (moy)']:.4f} ± {row['Recall (std)']:.4f}")
        print(f"  F1-Score  : {row['F1 (moy)']:.4f} ± {row['F1 (std)']:.4f}")
        print(f"  ROC-AUC   : {row['ROC-AUC (moy)']:.4f} ± {row['ROC-AUC (std)']:.4f}")
        print(f"  ✅ {name} terminé")
    
    # Tableau récapitulatif
    df_cv = pd.DataFrame(summary_rows).set_index('Modèle')
    print("\n📊 TABLEAU RÉCAPITULATIF CROSS-VALIDATION\n")
    print(df_cv.to_string())
    df_cv.to_csv("results/cross_validation_results.csv")
    print("\n✅ Résultats sauvegardés dans results/cross_validation_results.csv")
    
    # ── GRAPHIQUE 1 : F1-Score par fold ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Cross-Validation 5-Folds — Stabilité des Modèles",
                 fontsize=14, fontweight='bold')
    
    # Boxplot F1-Score
    f1_data  = [all_results[m]['test_f1'] for m in models]
    auc_data = [all_results[m]['test_roc_auc'] for m in models]
    names    = list(models.keys())
    short    = ["LR", "RF", "XGBoost", "MLP"]
    
    bp1 = axes[0].boxplot(f1_data, labels=short, patch_artist=True,
                          medianprops={'color': 'red', 'linewidth': 2})
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12']
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_title("F1-Score par fold", fontweight='bold')
    axes[0].set_ylabel("F1-Score")
    axes[0].set_ylim(0.5, 1.05)
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].spines[['top', 'right']].set_visible(False)
    
    # Boxplot ROC-AUC
    bp2 = axes[1].boxplot(auc_data, labels=short, patch_artist=True,
                          medianprops={'color': 'red', 'linewidth': 2})
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_title("ROC-AUC par fold", fontweight='bold')
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.8, 1.02)
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].spines[['top', 'right']].set_visible(False)
    
    plt.tight_layout()
    plt.savefig("results/cross_validation_boxplots.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    # ── GRAPHIQUE 2 : Moyenne ± std par métrique ──
    fig, ax = plt.subplots(figsize=(13, 6))
    
    metrics_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metrics_keys   = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    x = np.arange(len(metrics_labels))
    width = 0.2
    
    for i, (name, color) in enumerate(zip(models.keys(), colors)):
        means = [all_results[name][f'test_{k}'].mean() for k in metrics_keys]
        stds  = [all_results[name][f'test_{k}'].std()  for k in metrics_keys]
        bars  = ax.bar(x + i * width, means, width,
                       label=name, color=color, alpha=0.8,
                       yerr=stds, capsize=4, edgecolor='white')
    
    ax.set_title("Cross-Validation — Moyenne ± Écart-type par Modèle",
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics_labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.legend(loc='lower right', fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3)
    
    for container in ax.containers:
        try:
            ax.bar_label(container, fmt='%.3f', fontsize=6.5,
                        padding=2, rotation=90)
        except AttributeError:
            pass
    
    plt.tight_layout()
    plt.savefig("results/cross_validation_metrics.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✅ Graphiques sauvegardés dans results/")
    print("\n🎉 CROSS-VALIDATION TERMINÉE !")
    print("="*55)
    
    return df_cv

if __name__ == "__main__":
    run_cross_validation()