import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

class MLClassifier:
    def __init__(self):
        try:
            self.model = pickle.load(open("model.pkl", "rb"))
            self.vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
        except:
            self.model = None
            self.vectorizer = None

    def predict(self, text):
        if not self.model:
            return None

        vec = self.vectorizer.transform([text])
        pred = self.model.predict(vec)[0]
        prob = self.model.predict_proba(vec)[0]

        return {
            "label": int(pred),
            "confidence": float(prob[pred])
        }