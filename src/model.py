import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

def train_and_save_model(data_path, models_dir):
    print("Loading data...")
    df = pd.read_csv(data_path)
    
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    print("Running GridSearchCV...")
    param_grid = {
        'n_neighbors': np.arange(3, 31, 2),
        'weights': ['uniform', 'distance'],
        'metric': ['euclidean', 'manhattan', 'minkowski']
    }

    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    best_model = grid_search.best_estimator_
    print(f"Best Parameters Found: {grid_search.best_params_}")

    os.makedirs(models_dir, exist_ok=True)
    
    with open(os.path.join(models_dir, 'knn_model.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
        
    with open(os.path.join(models_dir, 'knn_scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
        
    print(f"Artifacts saved to {models_dir}")
    
    return best_model, scaler, X_test, y_test

if __name__ == "__main__":
    # You can run this directly from the terminal to generate your .pkl files
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'diabetes.csv')
    models_dir = os.path.join(base_dir, 'models')
    
    train_and_save_model(data_path, models_dir)