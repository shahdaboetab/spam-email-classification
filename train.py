"""
Training script for Spam Email Classification.
By default it expects dataset at /kaggle/input/spam-email-dataset/emails.csv

Usage:
    python train.py --data_path path/to/emails.csv
"""
import argparse
import os

import joblib
from Data_helper import load_dataset, train_test_split_df
from preprocessing import build_vectorizer, save_vectorizer, clean_text
from model_utils import train_and_select, save_model, evaluate_model
from sklearn.model_selection import train_test_split


def main(data_path=None, test_size=0.2, random_state=42):
    if data_path is None:
        data_path = '/kaggle/input/spam-email-dataset/emails.csv'
    print(f"Loading dataset from {data_path}...")
    df = load_dataset(data_path)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split_df(df, test_size=test_size, random_state=random_state)
    # further split train into train/val
    X_tr, X_val, y_tr, y_val = train_test_split(X_train_raw, y_train, test_size=0.1, random_state=random_state, stratify=y_train)
    print("Building TF-IDF vectorizer...")
    vect = build_vectorizer(X_tr)
    X_tr_vec = vect.transform(X_tr)
    X_val_vec = vect.transform(X_val)
    X_test_vec = vect.transform(X_test_raw)
    print("Training models and selecting the best one...")
    best_name, best_model, results = train_and_select(X_tr_vec, y_tr, X_val_vec, y_val)
    print("Results:", {k: {'f1':v['f1'], 'acc':v['acc']} for k,v in results.items()})
    print(f"Best model: {best_name}")
    # evaluate on test
    report = evaluate_model(best_model, X_test_vec, y_test)
    print("Test evaluation:\n", report)
    # save artefacts
    print("Saving model and vectorizer to Model/ ...")
    save_model(best_model, path=os.path.join('Model','best_model.joblib'))
    save_vectorizer(vect, path=os.path.join('Model','vectorizer.joblib'))
    # save a small metadata file
    meta = {'best_model': best_name}
    joblib.dump(meta, os.path.join('Model','meta.joblib'))
    print("Done.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', type=str, default=None, help='Path to CSV dataset')
    args = parser.parse_args()
    main(data_path=args.data_path)
