import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification

def train_synthetic_model(path):
    
    X, y = make_classification(n_samples=1500, n_features=13, n_informative=10, n_redundant=1, random_state=42)
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    pipe.fit(X, y)
    joblib.dump(pipe, path)
    return pipe

def load_or_train_model(path):
    if os.path.exists(path):
        try:
            model = joblib.load(path)
            return model
        except Exception:
            pass
    
    return train_synthetic_model(path)

def predict_proba_single(model, features):
    
    X = np.array(features).reshape(1, -1)
    proba = model.predict_proba(X)[0][1]  
    return float(proba)
