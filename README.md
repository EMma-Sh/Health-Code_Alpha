# Disease Prediction - Code Mentor Simple Project (Task 2)

**Objective:** Predict diseases (Heart Disease, Diabetes, Breast Cancer) from structured medical data using simple, reliable Python code.

**What this ZIP contains:**
- `requirements.txt` : Python packages required.
- `data/` : (empty) Place datasets here (instructions below).
- `download_instructions.txt` : How to get datasets from Kaggle or UCI.
- `train.py` : Single script that trains models (SVM, Logistic Regression, Random Forest, XGBoost) on each dataset and outputs metrics.
- `utils.py` : Helper functions for loading datasets and basic preprocessing.
- `run_all.py` : Convenience script to run training for all datasets.
- `models/` : (created at runtime) saved model files.
- `example_outputs.txt` : Example of expected console output.

**Important - Datasets (place them into `data/` folder):**
We use three widely available datasets. You can download them from Kaggle or the UCI repository.

1. **Heart Disease (UCI)**:
   - Kaggle slug (example): `uciml/heart-disease-uci`
   - Expected filename after download/unzip: `data/heart.csv`
2. **Pima Indians Diabetes**:
   - Kaggle slug: `paultimothymooney/pima-indians-diabetes-database`
   - Expected filename: `data/diabetes.csv`
3. **Breast Cancer Wisconsin (Original or Diagnostic)**:
   - Kaggle slug (example): `uciml/breast-cancer-wisconsin-data`
   - Expected filename: `data/breast_cancer.csv`

**How to download from Kaggle (recommended):**
1. Install Kaggle CLI: `pip install kaggle`
2. Create an API token on Kaggle (Account -> Create New API Token). This downloads `kaggle.json`.
3. Place `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json` (Windows) or `~/.kaggle/kaggle.json` (Linux/Mac).
4. Use these commands (example):
   - `kaggle datasets download -d uciml/heart-disease-uci -p data --unzip`
   - `kaggle datasets download -d paultimothymooney/pima-indians-diabetes-database -p data --unzip`
   - `kaggle datasets download -d uciml/breast-cancer-wisconsin-data -p data --unzip`

**If Kaggle not available:** You can manually download CSVs from UCI or Kaggle web pages and place them in `data/` with the filenames above.

**Run the project (after placing datasets):**
1. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   # Windows (cmd):
   venv\Scripts\activate
   # PowerShell:
   .\venv\Scripts\Activate.ps1
   # mac/linux:
   source venv/bin/activate
   ```
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the full training and evaluation:
   ```bash
   python run_all.py
   ```

**Support / Errors:** If you see ModuleNotFoundError (e.g., torch, xgboost), run `pip install -r requirements.txt` or ask for help and paste the exact error message.

Good luck — paste any error here and I will help fix it step-by-step.
