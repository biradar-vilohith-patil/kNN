import pickle
import numpy as np
import os

def load_artifacts():
    # Resolve paths dynamically based on where this file is located
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'knn_model.pkl')
    scaler_path = os.path.join(base_dir, 'models', 'knn_scaler.pkl')
    
    with open(model_path, 'rb') as m, open(scaler_path, 'rb') as s:
        return pickle.load(m), pickle.load(s)

def run_inference(features_list):
    """
    Takes a list of features, scales them, and returns the prediction and confidence.
    """
    model, scaler = load_artifacts()
    
    features_array = np.array([features_list])
    scaled_features = scaler.transform(features_array)
    
    prediction = model.predict(scaled_features)[0]
    probability = model.predict_proba(scaled_features)[0][prediction] * 100
    
    return prediction, probability