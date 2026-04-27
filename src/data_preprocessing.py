import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
import joblib
import os

def load_and_prepare(path="data/predictive_maintenance_v3.csv"):
    df = pd.read_csv(path)
    
    print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    print(f"Valeurs manquantes :\n{df.isnull().sum()}\n")
    
    TARGET = 'failure_within_24h'
    
    # Colonnes à exclure (autres cibles + identifiants)
    drop_cols = ['timestamp', 'machine_id', 'failure_type', 'rul_hours', 'estimated_repair_cost']
    drop_cols = [c for c in drop_cols if c in df.columns]
    
    X = df.drop(columns=[TARGET] + drop_cols)
    y = df[TARGET]
    
    print(f"Distribution cible :\n{y.value_counts()}")
    print(f"Taux de panne : {y.mean():.2%}\n")
    
    # Colonnes numériques et catégorielles
    num_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"Features numériques : {num_cols}")
    print(f"Features catégorielles : {cat_cols}\n")
    
    # Pipeline numérique
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline catégoriel
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])
    
    # Split stratifié
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train : {X_train.shape[0]} | Test : {X_test.shape[0]}")
    
    return X_train, X_test, y_train, y_test, preprocessor, num_cols, cat_cols