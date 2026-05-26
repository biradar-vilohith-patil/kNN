import os
import pickle
from sklearn.metrics import classification_report, accuracy_score
from src.model import train_and_save_model 

def evaluate_performance(model, scaler, X_test, y_test):
    print("Evaluating model performance...")
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

if __name__ == "__main__":
    # Simulate a run that trains and then evaluates
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'data', 'diabetes.csv')
    models_dir = os.path.join(base_dir, 'models')
    
    model, scaler, X_test, y_test = train_and_save_model(data_path, models_dir)
    evaluate_performance(model, scaler, X_test, y_test)