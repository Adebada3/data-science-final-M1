import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    RocCurveDisplay
)
import os

os.makedirs("results", exist_ok=True)

# ── ÉVALUATION D'UN MODÈLE ──
def evaluate_model(name, model, X_test, y_test, is_mlp=False, preprocessor=None, threshold=0.5):
    if is_mlp:
        X_proc = preprocessor.transform(X_test)
        y_proba = model.predict(X_proc).flatten()
    else:
        y_proba = model.predict_proba(X_test)[:, 1]
    
    y_pred = (y_proba >= threshold).astype(int)
    
    metrics = {
        'Modèle':     name,
        'Accuracy':   round(accuracy_score(y_test, y_pred), 4),
        'Precision':  round(precision_score(y_test, y_pred, zero_division=0), 4),
        'Recall':     round(recall_score(y_test, y_pred, zero_division=0), 4),
        'F1-Score':   round(f1_score(y_test, y_pred, zero_division=0), 4),
        'ROC-AUC':    round(roc_auc_score(y_test, y_proba), 4)
    }
    
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"{'='*40}")
    for k, v in metrics.items():
        if k != 'Modèle':
            print(f"  {k:<12}: {v}")
    
    return metrics, y_pred, y_proba

# ── TABLEAU COMPARATIF ──
def compare_all_models(results):
    df = pd.DataFrame(results).set_index('Modèle')
    print("\n📊 TABLEAU COMPARATIF\n")
    print(df.to_string())
    df.to_csv("results/model_metrics.csv")
    print("\n✅ Résultats sauvegardés dans results/model_metrics.csv")
    return df

# ── MATRICES DE CONFUSION ──
def plot_confusion_matrices(cms_dict):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Matrices de Confusion — Comparaison des Modèles", fontsize=14, fontweight='bold')
    
    for ax, (name, cm) in zip(axes.flatten(), cms_dict.items()):
        sns.heatmap(cm, annot=True, fmt='d', ax=ax, cmap='Blues',
                    xticklabels=['Sain', 'Panne'],
                    yticklabels=['Sain', 'Panne'])
        ax.set_title(name, fontweight='bold')
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
    
    plt.tight_layout()
    plt.savefig("results/confusion_matrices.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Matrices sauvegardées dans results/confusion_matrices.png")

# ── COURBES ROC ──
def plot_roc_curves(probas_dict, y_test):
    plt.figure(figsize=(10, 7))
    
    colors = ['#e74c3c', '#2ecc71', '#3498db', '#f39c12']
    for (name, y_proba), color in zip(probas_dict.items(), colors):
        RocCurveDisplay.from_predictions(
            y_test, y_proba, name=name, ax=plt.gca(), color=color
        )
    
    plt.plot([0, 1], [0, 1], 'k--', label='Aléatoire')
    plt.title("Courbes ROC — Comparaison des Modèles", fontsize=13, fontweight='bold')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig("results/roc_curves.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Courbes ROC sauvegardées dans results/roc_curves.png")

# ── GRAPHIQUE COMPARATIF DES MÉTRIQUES ──
def plot_metrics_comparison(df_results):
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    df_plot = df_results[metrics]
    
    ax = df_plot.plot(kind='bar', figsize=(13, 6), ylim=(0, 1.05),
                      colormap='Set2', edgecolor='white', linewidth=0.5)
    
    ax.set_title("Comparaison des Performances — Tous les Modèles",
                 fontsize=13, fontweight='bold')
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(loc='lower right')
    ax.set_xticklabels(df_plot.index, rotation=30, ha='right')
    
    # Valeurs sur les barres
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
    
    plt.tight_layout()
    plt.savefig("results/metrics_comparison.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("✅ Comparaison sauvegardée dans results/metrics_comparison.png")