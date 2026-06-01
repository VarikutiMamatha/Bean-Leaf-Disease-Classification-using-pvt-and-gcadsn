"""
Test script to verify model predictions on sample images.
"""
import os
import sys
from pathlib import Path
import json
from predict import predict_image, load_trained_model

def test_model():
    # Load the model once
    try:
        model = load_trained_model()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Check if prevention methods are loaded
    with open('prevention_methods.json', 'r') as f:
        prevention = json.load(f)
    print(f"Available prevention methods: {list(prevention.keys())}")
    
    # Test directory with sample images
    test_dir = Path("./dataset/test")
    if not test_dir.exists():
        print(f"Test directory not found: {test_dir}")
        return
    
    # Test one image from each class
    classes = [d for d in os.listdir(test_dir) if os.path.isdir(test_dir / d)]
    print(f"Found classes: {classes}")
    
    for class_name in classes:
        class_dir = test_dir / class_name
        images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        
        if not images:
            print(f"No images found in {class_dir}")
            continue
        
        # Test the first image from this class
        test_image = class_dir / images[0]
        print(f"\nTesting image: {test_image} (Expected class: {class_name})")
        
        # Get prediction
        result = predict_image(test_image, model=model)
        
        # Print results
        print(f"Predicted class: {result['label']}")
        print(f"Confidence: {result['confidence']:.4f}")
        if 'stage' in result:
            print(f"Disease stage: {result['stage']}")
        print(f"Prevention methods: {len(result['prevention'])} found")
        
        # Print top 3 class probabilities
        probs = result['all_probabilities']
        sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
        print("Top 3 probabilities:")
        for cls, prob in sorted_probs:
            print(f"  {cls}: {prob:.4f}")

if __name__ == "__main__":
    test_model()