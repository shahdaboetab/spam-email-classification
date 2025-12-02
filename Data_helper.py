import pandas as pd
from sklearn.model_selection import train_test_split
import os

def load_dataset(path=None):
    """Load dataset CSV. default path is /kaggle/input/spam-email-dataset/emails.csv"""
    if path is None:
        path = '/kaggle/input/spam-email-dataset/emails.csv'
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Provide correct path.")
    df = pd.read_csv(path, encoding='latin1')
    # try to detect common columns
    # expected: 'text' or 'message' and 'spam' or 'label'
    if 'text' in df.columns:
        text_col = 'text'
    elif 'message' in df.columns:
        text_col = 'message'
    elif 'Email' in df.columns:
        text_col = 'Email'
    else:
        # fallback to first string-like column
        text_col = df.select_dtypes(include=['object']).columns[0]
    # label column
    if 'spam' in df.columns:
        label_col = 'spam'
    elif 'label' in df.columns:
        label_col = 'label'
    elif 'class' in df.columns:
        label_col = 'class'
    else:
        # try to infer numeric column
        candidates = [c for c in df.columns if df[c].dropna().isin([0,1]).all()]
        label_col = candidates[0] if candidates else None
    if label_col is None:
        raise ValueError('Could not find label column. Ensure dataset contains a spam/label column.')
    df = df[[text_col, label_col]].rename(columns={text_col: 'text', label_col: 'label'}).dropna()
    # convert label to 0/1 if necessary
    if df['label'].dtype == object:
        df['label'] = df['label'].str.lower().map({'spam':1,'ham':0,'0':0,'1':1}).astype(int)
    return df

def train_test_split_df(df, test_size=0.2, random_state=42):
    X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'],
                                                        test_size=test_size,
                                                        random_state=random_state,
                                                        stratify=df['label'])
    return X_train, X_test, y_train, y_test
