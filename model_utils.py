
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import joblib, os

def train_and_select(X_train, y_train, X_val, y_val):
    # Try two simple models and pick best by f1
    models = {
        'logreg': LogisticRegression(max_iter=1000),
        'nb': MultinomialNB()
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        f1 = f1_score(y_val, preds)
        acc = accuracy_score(y_val, preds)
        results[name] = {'model': model, 'f1': f1, 'acc': acc}
    # pick best f1
    best_name = max(results.keys(), key=lambda n: results[n]['f1'])
    best_model = results[best_name]['model']
    return best_name, best_model, results

def save_model(model, path='Model/best_model.joblib'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    report = classification_report(y_test, preds, output_dict=True)
    return report
