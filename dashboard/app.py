import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import requests
import os

# ── CONFIG ──
st.set_page_config(
    page_title="Maintenance Prédictive Industrielle",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://localhost:8000"

# ── CHARGEMENT DES DONNÉES ET MODÈLES ──
@st.cache_data
def load_data():
    return pd.read_csv("data/predictive_maintenance_v3.csv")

@st.cache_resource
def load_models():
    models = {}
    paths = {
        "Logistic Regression": "models/logistic_regression.pkl",
        "Random Forest":       "models/random_forest.pkl",
        "XGBoost":             "models/gradient_boosting.pkl",
    }
    for name, path in paths.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models

@st.cache_data
def load_results():
    if os.path.exists("results/model_metrics.csv"):
        return pd.read_csv("results/model_metrics.csv", index_col=0)
    return None

df       = load_data()
models   = load_models()
df_results = load_results()

# ── SIDEBAR ──
st.sidebar.image("https://img.icons8.com/color/96/factory.png", width=80)
st.sidebar.title("🏭 Maintenance Prédictive")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigation", [
    "📊 Vue d'ensemble",
    "🔍 Analyse Exploratoire",
    "🤖 Comparaison des Modèles",
    "🎯 Prédiction en Temps Réel",
    "📌 Importance des Variables"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset**")
st.sidebar.metric("Enregistrements", f"{len(df):,}")
st.sidebar.metric("Taux de panne", f"{df['failure_within_24h'].mean():.1%}")

# ════════════════════════════════════════
# PAGE 1 — VUE D'ENSEMBLE
# ════════════════════════════════════════
if page == "📊 Vue d'ensemble":
    st.title("🏭 Système Intelligent de Maintenance Prédictive")
    st.markdown("### Plateforme d'aide à la décision pour la prévention des pannes industrielles")
    st.markdown("---")

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    total     = len(df)
    pannes    = int(df['failure_within_24h'].sum())
    sains     = total - pannes
    taux      = df['failure_within_24h'].mean()

    col1.metric("📋 Total machines", f"{total:,}")
    col2.metric("✅ Machines saines", f"{sains:,}")
    col3.metric("⚠️ Pannes dans 24h", f"{pannes:,}")
    col4.metric("📉 Taux de panne", f"{taux:.1%}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribution des classes")
        fig, ax = plt.subplots(figsize=(6, 4))
        counts = df['failure_within_24h'].value_counts()
        bars = ax.bar(['✅ Sain', '⚠️ Panne dans 24h'],
                      counts.values,
                      color=['#2ecc71', '#e74c3c'],
                      edgecolor='white', linewidth=1.5)
        for bar, val in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                    f'{val:,}', ha='center', fontweight='bold')
        ax.set_ylabel("Nombre d'enregistrements")
        ax.set_title("Déséquilibre des classes", fontweight='bold')
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Répartition par type de machine")
        fig, ax = plt.subplots(figsize=(6, 4))
        machine_counts = df['machine_type'].value_counts()
        ax.pie(machine_counts.values,
               labels=machine_counts.index,
               autopct='%1.1f%%',
               colors=['#3498db','#e74c3c','#2ecc71','#f39c12'],
               startangle=90)
        ax.set_title("Types de machines", fontweight='bold')
        st.pyplot(fig)
        plt.close()

    st.markdown("---")
    st.subheader("📋 Aperçu du dataset")
    st.dataframe(df.head(10), use_container_width=True)

# ════════════════════════════════════════
# PAGE 2 — ANALYSE EXPLORATOIRE
# ════════════════════════════════════════
elif page == "🔍 Analyse Exploratoire":
    st.title("🔍 Analyse Exploratoire des Données")
    st.markdown("---")

    num_features = ['vibration_rms', 'temperature_motor', 'current_phase_avg',
                    'pressure_level', 'rpm', 'hours_since_maintenance', 'ambient_temp']

    # Statistiques descriptives
    st.subheader("📊 Statistiques descriptives")
    st.dataframe(df[num_features].describe().round(2), use_container_width=True)
    st.markdown("---")

    # Distribution + boxplot
    st.subheader("📈 Distribution des capteurs")
    feature = st.selectbox("Choisir un capteur :", num_features)

    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        df[feature].hist(bins=50, ax=ax, color='steelblue', edgecolor='white')
        ax.set_title(f"Distribution — {feature}", fontweight='bold')
        ax.set_xlabel(feature)
        ax.set_ylabel("Fréquence")
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        df.boxplot(column=feature, by='failure_within_24h', ax=ax,
                   patch_artist=True)
        ax.set_title(f"{feature} selon la classe", fontweight='bold')
        ax.set_xlabel("0 = Sain  |  1 = Panne dans 24h")
        plt.suptitle("")
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # Matrice de corrélation
    st.subheader("🔗 Matrice de corrélation")
    fig, ax = plt.subplots(figsize=(10, 7))
    corr_cols = num_features + ['failure_within_24h']
    mask = np.triu(np.ones_like(df[corr_cols].corr(), dtype=bool))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt='.2f',
                cmap='coolwarm', ax=ax, mask=mask,
                linewidths=0.5, square=True)
    ax.set_title("Corrélations entre variables", fontsize=13, fontweight='bold')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")

    # Taux de panne par mode opératoire
    st.subheader("⚙️ Taux de panne par mode opératoire")
    fig, ax = plt.subplots(figsize=(8, 4))
    taux_mode = df.groupby('operating_mode')['failure_within_24h'].mean().sort_values(ascending=False)
    bars = ax.bar(taux_mode.index, taux_mode.values * 100,
                  color='#e74c3c', edgecolor='white', linewidth=1.5)
    for bar, val in zip(bars, taux_mode.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1%}', ha='center', fontsize=10)
    ax.set_ylabel("Taux de panne (%)")
    ax.set_title("Risque de panne par mode opératoire", fontweight='bold')
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════
# PAGE 3 — COMPARAISON DES MODÈLES
# ════════════════════════════════════════
elif page == "🤖 Comparaison des Modèles":
    st.title("🤖 Comparaison des Modèles ML/DL")
    st.markdown("---")

    if df_results is not None:
        st.subheader("📊 Tableau des performances")

        def highlight_max(s):
            is_max = s == s.max()
            return ['background-color: #d4edda; font-weight: bold'
                    if v else '' for v in is_max]

        styled = df_results.style.apply(highlight_max, axis=0)
        st.dataframe(styled, use_container_width=True)
        st.markdown("---")

        # Graphique comparatif
        st.subheader("📈 Comparaison visuelle")
        metrics_choice = st.multiselect(
            "Choisir les métriques à afficher :",
            ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            default=['F1-Score', 'ROC-AUC', 'Recall']
        )

        if metrics_choice:
            fig, ax = plt.subplots(figsize=(12, 5))
            df_results[metrics_choice].plot(kind='bar', ax=ax,
                                             colormap='Set2',
                                             edgecolor='white',
                                             ylim=(0, 1.1))
            ax.set_title("Performances comparées des modèles",
                         fontsize=13, fontweight='bold')
            ax.set_xticklabels(df_results.index, rotation=30, ha='right')
            ax.legend(loc='lower right')
            ax.spines[['top','right']].set_visible(False)
            for container in ax.containers:
                ax.bar_label(container, fmt='%.3f', fontsize=7, padding=2)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.markdown("---")

        # Images générées
        col1, col2 = st.columns(2)
        with col1:
            if os.path.exists("results/roc_curves.png"):
                st.image("results/roc_curves.png",
                         caption="Courbes ROC", use_container_width=True)
        with col2:
            if os.path.exists("results/confusion_matrices.png"):
                st.image("results/confusion_matrices.png",
                         caption="Matrices de confusion", use_container_width=True)
    else:
        st.warning("⚠️ Lance d'abord `python3 main_train.py` pour générer les résultats.")

# ════════════════════════════════════════
# PAGE 4 — PRÉDICTION EN TEMPS RÉEL
# ════════════════════════════════════════
elif page == "🎯 Prédiction en Temps Réel":
    st.title("🎯 Simulation & Prédiction de Panne")
    st.markdown("Ajustez les paramètres capteurs et obtenez une prédiction instantanée.")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**🔧 Capteurs mécaniques**")
        vibration  = st.slider("Vibration RMS", 0.0, 5.0, 0.5, 0.01)
        rpm        = st.slider("RPM", 500.0, 6000.0, 3200.0, 50.0)
        pressure   = st.slider("Pression (bar)", 0.0, 15.0, 5.0, 0.1)

    with col2:
        st.markdown("**🌡️ Capteurs thermiques**")
        temperature = st.slider("Température moteur (°C)", 20.0, 150.0, 75.0, 0.5)
        ambient     = st.slider("Température ambiante (°C)", 0.0, 50.0, 22.0, 0.5)
        current     = st.slider("Courant de phase (A)", 0.0, 30.0, 12.0, 0.1)

    with col3:
        st.markdown("**⚙️ Paramètres machine**")
        hours_maint  = st.slider("Heures depuis maintenance", 0.0, 500.0, 120.0, 1.0)
        machine_type = st.selectbox("Type de machine", ["TypeA", "TypeB", "TypeC"])
        mode         = st.selectbox("Mode opératoire",
                                    ["normal", "high_load", "maintenance", "idle"])
        model_choice = st.selectbox("Modèle à utiliser", list(models.keys()))

    st.markdown("---")

    if st.button("🔮 Lancer la prédiction", type="primary", use_container_width=True):

        input_data = {
            "vibration_rms":          vibration,
            "temperature_motor":      temperature,
            "current_phase_avg":      current,
            "pressure_level":         pressure,
            "rpm":                    rpm,
            "hours_since_maintenance": hours_maint,
            "ambient_temp":           ambient,
            "machine_type":           machine_type,
            "operating_mode":         mode
        }

        # Essai via API, fallback direct
        proba = None
        try:
            resp = requests.post(f"{API_URL}/predict",
                                 json=input_data, timeout=3)
            if resp.status_code == 200:
                proba = resp.json()['probability']
        except:
            pass

        if proba is None:
            try:
                input_df = pd.DataFrame([input_data])
                proba = float(models[model_choice].predict_proba(input_df)[0, 1])
            except Exception as e:
                st.error(f"Erreur : {e}")
                st.stop()

        prediction = int(proba >= 0.5)

        # Affichage résultat
        col1, col2 = st.columns([1, 2])

        with col1:
            if prediction == 1:
                st.error(f"## ⚠️ RISQUE DE PANNE")
                st.metric("Probabilité de panne", f"{proba:.1%}")
            else:
                st.success(f"## ✅ MACHINE SAINE")
                st.metric("Probabilité de panne", f"{proba:.1%}")

            if proba >= 0.7:
                st.error("Niveau de risque : **ÉLEVÉ 🔴**")
                st.markdown("👉 **Action recommandée : intervention immédiate**")
            elif proba >= 0.4:
                st.warning("Niveau de risque : **MOYEN 🟡**")
                st.markdown("👉 **Action recommandée : surveillance renforcée**")
            else:
                st.success("Niveau de risque : **FAIBLE 🟢**")
                st.markdown("👉 **Action recommandée : maintenance planifiée normale**")

        with col2:
            # Jauge visuelle
            fig, ax = plt.subplots(figsize=(8, 2))
            color = '#e74c3c' if proba >= 0.5 else '#2ecc71'
            ax.barh(0, proba, color=color, height=0.5, label='Risque')
            ax.barh(0, 1 - proba, left=proba,
                    color='#ecf0f1', height=0.5, label='Sécurité')
            ax.axvline(x=0.5, color='orange', linestyle='--',
                       linewidth=2, label='Seuil (50%)')
            ax.set_xlim(0, 1)
            ax.set_yticks([])
            ax.set_xlabel("Probabilité de panne")
            ax.set_title(f"Score de risque : {proba:.1%}", fontweight='bold')
            ax.legend(loc='upper right', fontsize=9)
            ax.spines[['top','right','left']].set_visible(False)
            st.pyplot(fig)
            plt.close()

            st.markdown("**Paramètres saisis :**")
            st.json(input_data)

# ════════════════════════════════════════
# PAGE 5 — IMPORTANCE DES VARIABLES
# ════════════════════════════════════════
elif page == "📌 Importance des Variables":
    st.title("📌 Importance des Variables & Interprétabilité")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "🌲 Random Forest", "⚡ XGBoost", "🔬 SHAP"
    ])

    with tab1:
        st.subheader("Feature Importance — Random Forest")
        path = "results/feature_importance_Random_Forest.png"
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning("Lance d'abord main_train.py")

    with tab2:
        st.subheader("Feature Importance — XGBoost")
        path = "results/feature_importance_XGBoost.png"
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.warning("Lance d'abord main_train.py")

        st.subheader("Permutation Importance — XGBoost")
        path = "results/permutation_importance_XGBoost.png"
        if os.path.exists(path):
            st.image(path, use_container_width=True)

    with tab3:
        st.subheader("SHAP — Analyse globale")
        col1, col2 = st.columns(2)
        with col1:
            path = "results/shap_summary_XGBoost.png"
            if os.path.exists(path):
                st.image(path, caption="SHAP Beeswarm",
                         use_container_width=True)
            else:
                st.warning("Lance d'abord main_train.py")
        with col2:
            path = "results/shap_bar_XGBoost.png"
            if os.path.exists(path):
                st.image(path, caption="SHAP Importance globale",
                         use_container_width=True)

        st.markdown("---")
        st.info("""
        **Comment lire le SHAP Summary Plot ?**
        - Chaque point = une observation du dataset
        - **Axe X** : impact sur la prédiction (positif = augmente le risque)
        - **Couleur** : valeur de la feature (rouge = élevée, bleu = faible)
        - **Axe Y** : features classées par importance décroissante
        """)