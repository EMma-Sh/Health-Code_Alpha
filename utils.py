import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_dataset(name: str, data_dir: str = 'data'):
    """Load one of: 'heart', 'diabetes', 'breast'"""
    if name == 'heart':
        path = os.path.join(data_dir, 'heart.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected file not found: {path}")
        df = pd.read_csv(path)
        # heart dataset from UCI: target column might be 'target' or 'HeartDisease'
        if 'target' in df.columns:
            y = df['target']
            X = df.drop(columns=['target'])
        elif 'HeartDisease' in df.columns:
            y = df['HeartDisease']
            X = df.drop(columns=['HeartDisease'])
        else:
            # if unknown, try last column as target
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]
        return X, y

    if name == 'diabetes':
        path = os.path.join(data_dir, 'diabetes.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected file not found: {path}")
        df = pd.read_csv(path)
        # Pima dataset: usually column 'Outcome' is the target
        if 'Outcome' in df.columns:
            y = df['Outcome']
            X = df.drop(columns=['Outcome'])
        else:
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]
        return X, y

    if name == 'breast':
        path = os.path.join(data_dir, 'breast_cancer.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Expected file not found: {path}")
        df = pd.read_csv(path)
        # Many breast cancer datasets have 'diagnosis' or 'target'
        if 'diagnosis' in df.columns:
            # diagnosis: M/B -> convert to binary
            y = df['diagnosis'].map({'M':1, 'B':0})
            X = df.drop(columns=['diagnosis'])
        elif 'target' in df.columns:
            y = df['target']
            X = df.drop(columns=['target'])
        elif 'label' in df.columns:
            y = df['label']
            X = df.drop(columns=['label'])
        else:
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]
        # Drop non-numeric columns if present (like id)
        X = X.select_dtypes(include=['number'])
        return X, y

    raise ValueError('Unknown dataset name: ' + name)

def preprocess_split(X, y, test_size=0.2, random_state=42, scale=True):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    if scale:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        return X_train, X_test, y_train.values, y_test.values, scaler
    else:
        return X_train, X_test, y_train.values, y_test.values, None
