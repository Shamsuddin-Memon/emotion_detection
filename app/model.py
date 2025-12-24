import pandas as pd
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Download nltk resources
print("Downloading NLTK resources...")
try:
    nltk.download('punkt', quiet=True)
    print("Downloaded punkt")
    nltk.download('wordnet', quiet=True)
    print("Downloaded wordnet")
    nltk.download('stopwords', quiet=True)
    print("Downloaded stopwords")
    nltk.download('omw-1.4', quiet=True)
    print("Downloaded omw-1.4")
except Exception as e:
    print(f"Error downloading NLTK resources: {e}")

class EmotionDetector:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.model = MultinomialNB()
        self.is_trained = False

    def preprocess_text(self, text):
        # Convert to lowercase
        text = text.lower()
        # Remove punctuation and special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        # Tokenization
        tokens = nltk.word_tokenize(text)
        # Lemmatization and stop word removal
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens if word not in self.stop_words]
        return " ".join(tokens)

    def train(self, data_path):
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
        print("Data loaded. Starting preprocessing...")
        df['cleaned_text'] = df['text'].apply(self.preprocess_text)
        
        print("Preprocessing finished. Starting vectorization...")
        X = self.vectorizer.fit_transform(df['cleaned_text'])
        y = df['emotion']
        
        print("Vectorization finished. Splitting data...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("Training model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        print("Training finished. Evaluating...")
        y_pred = self.model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"Model Accuracy: {acc}")
        print(classification_report(y_test, y_pred))
        
        return acc

    def predict(self, text):
        if not self.is_trained:
            raise Exception("Model not trained yet!")
        
        cleaned_text = self.preprocess_text(text)
        features = self.vectorizer.transform([cleaned_text])
        prediction = self.model.predict(features)[0]
        # Get probabilities
        probs = self.model.predict_proba(features)[0]
        max_prob = np.max(probs)
        
        return prediction, max_prob

    def save_model(self, model_dir='C:/Users/User/.gemini/antigravity/scratch/emotion_detection/app'):
        print(f"Saving model and vectorizer to {model_dir}...")
        with open(os.path.join(model_dir, 'model.pkl'), 'wb') as f:
            pickle.dump(self.model, f)
        with open(os.path.join(model_dir, 'vectorizer.pkl'), 'wb') as f:
            pickle.dump(self.vectorizer, f)
        print("Model saved successfully.")

    def load_model(self, model_dir='C:/Users/User/.gemini/antigravity/scratch/emotion_detection/app'):
        with open(os.path.join(model_dir, 'model.pkl'), 'rb') as f:
            self.model = pickle.load(f)
        with open(os.path.join(model_dir, 'vectorizer.pkl'), 'rb') as f:
            self.vectorizer = pickle.load(f)
        self.is_trained = True

if __name__ == "__main__":
    detector = EmotionDetector()
    data_file = 'C:/Users/User/.gemini/antigravity/scratch/emotion_detection/data/data.csv'
    detector.train(data_file)
    detector.save_model()
    
    # Test prediction
    test_text = "I am so happy that this is working!"
    emotion, confidence = detector.predict(test_text)
    print(f"Text: {test_text}")
    print(f"Predicted Emotion: {emotion} (Confidence: {confidence:.2f})")
