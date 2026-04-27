# Système Intelligent de Maintenance Prédictive Industrielle

## Description
Plateforme complète de Data Science pour la prédiction de pannes industrielles dans les 24h,
développée dans le cadre du projet M1 Data Engineering — EFREI 2025-26.

## Stack technique
- Python 3.13
- Scikit-learn, XGBoost, TensorFlow/Keras
- Streamlit (dashboard), FastAPI (API REST)
- SHAP (interprétabilité), Matplotlib, Seaborn

## Structure du projet
projet/
├── data/                          # Dataset CSV
├── src/
│   ├── data_preprocessing.py      # Pipeline de nettoyage
│   ├── train_models.py            # 4 modèles ML/DL
│   ├── evaluate_models.py         # Métriques + graphiques
│   └── explain_models.py          # SHAP + feature importance
├── models/                        # Modèles sauvegardés (.pkl)
├── results/                       # Graphiques générés
├── api/
│   ├── main.py                    # FastAPI endpoints
│   └── schemas.py                 # Pydantic models
├── dashboard/
│   └── app.py                     # Streamlit dashboard
├── main_train.py                  # Script principal
└── README.md

## Installation
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

### 1. Entraîner les modèles
```bash
python3 main_train.py
```

### 2. Lancer le dashboard
```bash
streamlit run dashboard/app.py
```

### 3. Lancer l'API (optionnel)
```bash
uvicorn api.main:app --reload --port 8000
# Documentation Swagger : http://localhost:8000/docs
```

## Exemple de requête API
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "vibration_rms": 0.85,
    "temperature_motor": 95.2,
    "current_phase_avg": 18.3,
    "pressure_level": 7.3,
    "rpm": 4200,
    "hours_since_maintenance": 280,
    "ambient_temp": 28.5,
    "machine_type": "TypeA",
    "operating_mode": "high_load"
  }'
```

## Modèles comparés
| Modèle | Type | Complexité |
|--------|------|------------|
| Logistic Regression | ML classique | Baseline |
| Random Forest | Ensemble | Moyenne |
| XGBoost | Boosting | Élevée |
| MLP | Deep Learning | Élevée |

## Variable cible
`failure_within_24h` — Classification binaire
- 0 = Machine saine
- 1 = Panne probable dans les 24h

## Auteur
Cheryle Ebing'ne & Derya Keskin
Projet M1 Data Engineering — EFREI 2025-26