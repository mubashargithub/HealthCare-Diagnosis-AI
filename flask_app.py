import logging
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import joblib
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Configuration
VERSION = "1.0.1"
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
logger = logging.getLogger("AI-Microservice")

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'disease_model.h5')
CLASSES_PATH = os.path.join(MODELS_DIR, 'disease_classes.joblib')
SYMPTOMS_PATH = os.path.join(MODELS_DIR, 'symptom_list.joblib')

# State
model = None
disease_classes = None
symptom_list = None

def load_resources():
    global model, disease_classes, symptom_list
    try:
        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(MODEL_PATH)
            disease_classes = joblib.load(CLASSES_PATH)
            symptom_list = joblib.load(SYMPTOMS_PATH)
            logger.info(f"AI Engine v{VERSION} initialized successfully.")
        else:
            logger.warning("Engine files not found. Inference mode: SIMULATED.")
    except Exception as e:
        logger.error(f"Failed to load resources: {str(e)}")

load_resources()

@app.route('/predict', methods=['POST'])
def predict():
    start_time = datetime.now()
    if model is None:
        return jsonify({'success': False, 'error': 'Model unavailable'}), 503
    
    try:
        data = request.json
        user_symptoms = data.get('symptoms', [])
        
        if not user_symptoms:
            return jsonify({'success': False, 'error': 'Empty symptom list'}), 400
        
        # Vectorization
        input_vector = np.zeros(len(symptom_list))
        for s in user_symptoms:
            if s in symptom_list:
                idx = symptom_list.index(s)
                input_vector[idx] = 1
        
        # Inference
        probs = model.predict(input_vector.reshape(1, -1), verbose=0)[0]
        top_idx = np.argmax(probs)
        
        result = {
            'disease': disease_classes[top_idx],
            'confidence': float(round(probs[top_idx] * 100, 2)),
            'version': VERSION,
            'latency_ms': (datetime.now() - start_time).total_seconds() * 1000
        }
        
        logger.info(f"Prediction: {result['disease']} ({result['confidence']}%)")
        return jsonify({'success': True, 'data': result})
        
    except Exception as e:
        logger.error(f"Prediction Error: {str(e)}")
        return jsonify({'success': False, 'error': 'Inference failure'}), 500

start_time_meta = datetime.now().isoformat()

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'active',
        'version': VERSION,
        'model_loaded': model is not None,
        'uptime_start': start_time_meta
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
