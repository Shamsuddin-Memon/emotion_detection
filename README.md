# Emotion Detection Project

This project uses a Machine Learning model to detect emotions from text. It features a Flask web application for easy interaction.

## Prerequisites

- Python 3.7+
- pip (Python package installer)

## Setup

1.  **Clone the repository** (if you haven't already).
2.  **Navigate to the project directory**:
    ```bash
    cd emotion_detection
    ```
3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Running the Application

1.  **Start the Flask server**:
    ```bash
    python app.py
    ```
2.  **Open your browser** and navigate to:
    `http://127.0.0.1:5000`

## Project Structure

- `app.py`: The main Flask application entry point.
- `app/`: Contains the model logic (`model.py`) and saved model files.
- `data/`: Contains the training data (`data.csv`).
- `templates/`: Contains the HTML templates for the web interface.
- `requirements.txt`: List of Python dependencies.

## How it Works

The application uses a Multinomial Naive Bayes classifier with TF-IDF vectorization to predict emotions. If no pre-trained model is found in `app/model.pkl`, the application will automatically train a new model using the data in `data/data.csv` upon startup.
