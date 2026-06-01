# Bean Leaf Disease Detection

A machine learning application that detects diseases in bean plant leaves, classifies them, and provides prevention methods.

## Features

- **Disease Detection**: Identifies Angular Leaf Spot, Bean Rust, and Healthy bean leaves
- **Disease Staging**: Classifies disease severity as Early, Moderate, or Severe
- **Prevention Methods**: Provides specific prevention recommendations for each disease
- **Modern UI**: Clean, responsive interface with visual confidence indicators
- **Real-time Analysis**: Instant feedback on uploaded images

## Project Structure

- `app.py`: Flask web application with both backend and frontend integration
- `predict.py`: Core prediction functionality with model loading and image processing
- `train_model.py`: Model training script using EfficientNetB0 architecture
- `test_model.py`: Testing utility to verify model performance
- `dataset_preparation.py`: Downloads and prepares datasets from Kaggle
- `prevention_methods.json`: Prevention and remedy suggestions for diseases
- `class_indices.json`: Mapping between class indices and disease names
- `class_to_prevention.json`: Mapping between class names and prevention methods
- `requirements.txt`: Python dependencies

## Quick Start

1. **Install dependencies**:
   ```
   pip install -r requirements.txt
   ```

2. **Run the application**:
   ```
   python app.py
   ```
   The application will be available at http://127.0.0.1:5000

3. **Upload an image** of a bean leaf to get:
   - Disease classification
   - Confidence score
   - Disease stage (if applicable)
   - Prevention methods

## Training Your Own Model

1. **Prepare your dataset**:
   - Place your `kaggle.json` (Kaggle API key) in the project root or in `~/.kaggle/kaggle.json`
   - Run: `python dataset_preparation.py`

2. **Train the model**:
   ```
   python train_model.py
   ```
   The best model will be saved to `trained_model/model_weights.h5`

3. **Test your model**:
   ```
   python test_model.py
   ```

## Technical Details

- **Model**: EfficientNetB0 with custom classification layers
- **Image Size**: 224x224 pixels
- **Classes**: Angular Leaf Spot, Bean Rust, Healthy
- **Framework**: TensorFlow/Keras for model, Flask for web application

## Notes & Tips

- For best results, use clear, well-lit images of bean leaves
- The model performs best when the leaf fills most of the frame
- Disease staging is determined by prediction confidence:
  - Early: < 65% confidence
  - Moderate: 65-85% confidence
  - Severe: > 85% confidence

## Security

- Do not commit or share your `kaggle.json` publicly
- Regenerate your API token on Kaggle if you accidentally exposed it

## License

This project is licensed under the MIT License - see the LICENSE file for details.