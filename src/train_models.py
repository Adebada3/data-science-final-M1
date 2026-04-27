import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from xgboost import XGBClassifier

# ── MODÈLE 1 : Régression Logistique (Baseline) ──
def train_logistic(X_train, y_train, preprocessor):
    print("Entraînement Logistic Regression...")
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', LogisticRegression(
            class_weight='balanced',
            max_iter=1000,
            random_state=42
        ))
    ])
    model.fit(X_train, y_train)
    print("✅ Logistic Regression terminée")
    return model

# ── MODÈLE 2 : Random Forest ──
def train_random_forest(X_train, y_train, preprocessor):
    print("Entraînement Random Forest...")
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    print("✅ Random Forest terminé")
    return model

# ── MODÈLE 3 : XGBoost ──
def train_xgboost(X_train, y_train, preprocessor):
    print("Entraînement XGBoost...")
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    spw = neg / pos
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            scale_pos_weight=spw,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        ))
    ])
    model.fit(X_train, y_train)
    print("✅ XGBoost terminé")
    return model

# ── MODÈLE 4 : MLP Deep Learning (sklearn) ──
def train_mlp(X_train, y_train, preprocessor):
    print("Entraînement MLP (Deep Learning - sklearn)...")

    model = Pipeline([
        ('preprocessor', clone(preprocessor)),
        ('clf', MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation='relu',
            solver='adam',
            learning_rate_init=0.001,
            max_iter=50,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=5,
            random_state=42,
            verbose=True
        ))
    ])
    model.fit(X_train, y_train)
    print("✅ MLP terminé")
    return model, None