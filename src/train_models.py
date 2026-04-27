import numpy as np
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras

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

# ── MODÈLE 4 : MLP Deep Learning ──
def build_mlp(input_dim):
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.BatchNormalization(),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_mlp(X_train, y_train, preprocessor):
    print("Entraînement MLP (Deep Learning)...")
    
    from sklearn.base import clone
    prep_mlp = clone(preprocessor)
    prep_mlp.fit(X_train)
    X_train_proc = prep_mlp.transform(X_train)
    
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    class_weight = {0: 1.0, 1: float(neg / pos)}
    
    input_dim = X_train_proc.shape[1]
    
    # Architecture plus légère = beaucoup plus rapide
    mlp = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation='relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(32, activation='relu'),
        keras.layers.Dense(1, activation='sigmoid')
    ])
    mlp.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=5,               # réduit de 10 à 5
            restore_best_weights=True,
            monitor='val_loss'
        )
    ]
    
    mlp.fit(
        X_train_proc, y_train.values,
        epochs=30,                    # réduit de 100 à 30
        batch_size=512,               # augmenté pour aller plus vite
        validation_split=0.15,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1
    )
    
    print("✅ MLP terminé")
    return mlp, prep_mlp