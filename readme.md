# Spam Email Classification

This project provides a full pipeline for training a simple spam email classifier using TF-IDF + classical models (Logistic Regression, MultinomialNB).

Structure:
- Data_helper.py : dataset loading & splitting
- preprocessing.py : text cleaning & TF-IDF vectorizer
- model_utils.py : model training, selection, evaluation, saving
- train.py : orchestrates training and saves model/vectorizer to Model/
- Dashboard.py : Streamlit app to predict single emails (run with `streamlit run Dashboard.py`)

How to use:
1. Install requirements: `pip install -r requirements.txt`
2. Place dataset at `/kaggle/input/spam-email-dataset/emails.csv` or pass --data_path to train.py
3. Train: `python train.py --data_path /path/to/emails.csv`
4. Run dashboard: `streamlit run Dashboard.py`
