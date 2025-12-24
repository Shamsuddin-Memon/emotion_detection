from flask import Flask, render_template, request, jsonify
from app.model import EmotionDetector
import os

app = Flask(__name__)
detector = EmotionDetector()

# Try to load the model, if it doesn't exist, we might need to train it
model_path = 'C:/Users/User/.gemini/antigravity/scratch/emotion_detection/app/model.pkl'
if os.path.exists(model_path):
    detector.load_model()
else:
    print("Model not found, training...")
    data_path = 'C:/Users/User/.gemini/antigravity/scratch/emotion_detection/data/data.csv'
    detector.train(data_path)
    detector.save_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    
    emotion, confidence = detector.predict(text)
    return jsonify({
        'emotion': emotion,
        'confidence': float(confidence)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
