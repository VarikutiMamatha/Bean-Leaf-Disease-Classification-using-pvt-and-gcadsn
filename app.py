from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import os
import logging
from predict import predict_image, load_trained_model
import time
import uuid

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("app")

app = Flask(__name__)
CORS(app)

# Load model at startup
model = load_trained_model()

UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health():
    return jsonify({"status": "healthy", "timestamp": time.time()})

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        logger.warning("No file part in request")
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        logger.warning("No file selected")
        return jsonify({'error': 'No file selected'}), 400
    
    if file:
        # Generate unique filename
        filename = f"{uuid.uuid4()}_{file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)
        
        try:
            # Get prediction
            start_time = time.time()
            result = predict_image(filepath, model)
            prediction_time = time.time() - start_time
            
            # Add image path and processing time to result
            result['image_path'] = os.path.join('uploads', filename)
            result['processing_time'] = f"{prediction_time:.2f} seconds"
            
            logger.info(f"Prediction for {filename}: {result['label']} with confidence {result['confidence']:.4f}")
            return jsonify(result)
            
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Unknown error'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)