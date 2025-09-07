import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils import load_dataset, preprocess_split

MODELS_DIR = 'models'
os.makedirs(MODELS_DIR, exist_ok=True)

def train_and_eval(dataset_name):
    print(f"\n=== Dataset: {dataset_name} ===")
    X, y = load_dataset(dataset_name)
    X_train, X_test, y_train, y_test, scaler = preprocess_split(X, y)

    models = {
        'logistic': LogisticRegression(max_iter=1000),
        'rf': RandomForestClassifier(n_estimators=100, random_state=42),
        'svm': SVC(probability=True, random_state=42),
        'xgb': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    }

    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = None
        try:
            probs = model.predict_proba(X_test)[:,1]
        except Exception:
            pass
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        cm = confusion_matrix(y_test, preds)
        results[name] = {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'cm': cm.tolist()}
        print(f"{name} -> acc: {acc:.4f}, prec: {prec:.4f}, rec: {rec:.4f}, f1: {f1:.4f}")
        # save model + scaler
        model_path = os.path.join(MODELS_DIR, f"{dataset_name}__{name}.joblib")
        joblib.dump({'model': model, 'scaler': scaler}, model_path)
        print(f"Saved {model_path}")

    return results

if __name__ == '__main__':
    # Example: train on 'diabetes'. You can change to 'heart' or 'breast'
    for ds in ['diabetes', 'heart', 'breast']:
        try:
            res = train_and_eval(ds)
        except Exception as e:
            print('Error training', ds, ':', e)
            import traceback; traceback.print_exc()
