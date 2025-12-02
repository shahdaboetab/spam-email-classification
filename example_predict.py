# Simple script to load model and predict a single message from CLI
import joblib, argparse, os
from preprocessing import clean_text, load_vectorizer

def main(model_path='Model/best_model.joblib', vect_path='Model/vectorizer.joblib', text=None):
    if not os.path.exists(model_path) or not os.path.exists(vect_path):
        raise FileNotFoundError('Model or vectorizer missing. Run train.py first.')
    model = joblib.load(model_path)
    vect = joblib.load(vect_path)
    cleaned = clean_text(text)
    X = vect.transform([cleaned])
    pred = model.predict(X)[0]
    if hasattr(model, 'predict_proba'):
        conf = model.predict_proba(X).max()
        print('Prediction:', 'SPAM' if pred==1 else 'HAM', f'Confidence: {conf:.2%}')
    else:
        print('Prediction:', 'SPAM' if pred==1 else 'HAM')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--text', required=True)
    args=p.parse_args()
    main(text=args.text)
