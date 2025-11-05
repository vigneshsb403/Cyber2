#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Prediction script for Insider Threat Detection
This script allows you to predict whether a single data point represents malicious behavior
"""

import pandas as pd
import numpy as np
import joblib
import sys
import os
from keras.models import load_model

def predict_svm(input_data, model_path='svm_model.pkl', scaler_path='svm_scaler.pkl'):
    """
    Predict using SVM model
    
    Args:
        input_data: numpy array or pandas DataFrame with shape (1, 5) or (5,)
                   Features: [topic_id, topic_probability, action_id, scenario, day_of_week]
        model_path: path to saved SVM model
        scaler_path: path to saved scaler
    
    Returns:
        prediction: 'Malicious' or 'Normal'
        probability: confidence score
    """
    try:
        # Load model and scaler
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        # Ensure input is in correct shape
        if isinstance(input_data, pd.DataFrame):
            input_data = input_data.values
        
        if input_data.ndim == 1:
            input_data = input_data.reshape(1, -1)
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get probability/confidence score
        try:
            # For LinearSVC, use decision_function for confidence
            decision_score = model.decision_function(input_scaled)[0]
            # Convert to probability-like score (not true probability for LinearSVC)
            confidence = abs(decision_score)
        except:
            confidence = 1.0
        
        result = 'Malicious' if prediction == 1 else 'Normal'
        
        return result, confidence, 'SVM'
    
    except Exception as e:
        print(f"Error in SVM prediction: {e}")
        return None, None, 'SVM'


def predict_deep_learning(input_data, model_path='deep_learning_model.h5', scaler_path='deep_learning_scaler.pkl'):
    """
    Predict using Deep Learning (LSTM-CNN) model
    
    Args:
        input_data: numpy array or pandas DataFrame with shape (1, 5) or (5,)
                   Features: [topic_id, topic_probability, action_id, scenario, day_of_week]
        model_path: path to saved Keras model
        scaler_path: path to saved scaler
    
    Returns:
        prediction: 'Malicious' or 'Normal'
        probability: confidence score
    """
    try:
        # Load model and scaler
        model = load_model(model_path)
        scaler = joblib.load(scaler_path)
        
        # Ensure input is in correct shape
        if isinstance(input_data, pd.DataFrame):
            input_data = input_data.values
        
        if input_data.ndim == 1:
            input_data = input_data.reshape(1, -1)
        
        # Scale the input
        input_scaled = scaler.transform(input_data)
        
        # Make prediction
        predictions = model.predict(input_scaled)
        
        # Get class prediction and probability
        predicted_class = np.argmax(predictions[0])
        probability = float(predictions[0][predicted_class])
        
        result = 'Malicious' if predicted_class == 1 else 'Normal'
        
        return result, probability, 'Deep Learning (LSTM-CNN)'
    
    except Exception as e:
        print(f"Error in Deep Learning prediction: {e}")
        return None, None, 'Deep Learning'


def predict_from_file(input_file, model_type='svm'):
    """
    Predict from CSV file
    
    Args:
        input_file: path to CSV file with columns: topic_id, topic_prob, action_id, scenario, day_of_week
        model_type: 'svm' or 'deep' or 'both'
    """
    try:
        df = pd.read_csv(input_file)
        
        # Expected columns: topic_id, topic_prob, action_id, scenario, day_of_week
        required_cols = ['topic_id', 'topic_prob', 'action_id', 'scenario', 'day_of_week']
        
        if not all(col in df.columns for col in required_cols):
            print(f"Error: CSV file must contain columns: {required_cols}")
            print(f"Found columns: {list(df.columns)}")
            return
        
        results = []
        
        for idx, row in df.iterrows():
            input_data = row[required_cols].values.reshape(1, -1)
            
            print(f"\n{'='*60}")
            print(f"Processing Row {idx + 1}")
            print(f"{'='*60}")
            print(f"Input Features:")
            print(f"  Topic ID: {row['topic_id']}")
            print(f"  Topic Probability: {row['topic_prob']:.4f}")
            print(f"  Action ID: {row['action_id']}")
            print(f"  Scenario: {row['scenario']}")
            print(f"  Day of Week: {row['day_of_week']}")
            
            if model_type.lower() == 'svm' or model_type.lower() == 'both':
                if os.path.exists('svm_model.pkl') and os.path.exists('svm_scaler.pkl'):
                    result, confidence, model_name = predict_svm(input_data)
                    if result:
                        print(f"\n{model_name} Prediction: {result}")
                        print(f"Confidence Score: {confidence:.4f}")
                        results.append({
                            'row': idx + 1,
                            'model': model_name,
                            'prediction': result,
                            'confidence': confidence
                        })
                else:
                    print("\nSVM model files not found. Please train the model first.")
            
            if model_type.lower() == 'deep' or model_type.lower() == 'both':
                if os.path.exists('deep_learning_model.h5') and os.path.exists('deep_learning_scaler.pkl'):
                    result, probability, model_name = predict_deep_learning(input_data)
                    if result:
                        print(f"\n{model_name} Prediction: {result}")
                        print(f"Probability: {probability:.4f}")
                        results.append({
                            'row': idx + 1,
                            'model': model_name,
                            'prediction': result,
                            'confidence': probability
                        })
                else:
                    print("\nDeep Learning model files not found. Please train the model first.")
        
        return results
    
    except Exception as e:
        print(f"Error reading file: {e}")
        return None


def predict_single_input(topic_id, topic_prob, action_id, scenario, day_of_week, model_type='svm'):
    """
    Predict for a single input
    
    Args:
        topic_id: LDA topic ID (integer)
        topic_prob: Topic probability (float)
        action_id: Action ID (integer)
        scenario: Scenario number (integer)
        day_of_week: Day of week (0-6, where 0=Monday, 6=Sunday)
        model_type: 'svm' or 'deep' or 'both'
    """
    input_data = np.array([[topic_id, topic_prob, action_id, scenario, day_of_week]])
    
    print(f"\n{'='*60}")
    print(f"INSIDER THREAT DETECTION - PREDICTION")
    print(f"{'='*60}")
    print(f"\nInput Features:")
    print(f"  Topic ID: {topic_id}")
    print(f"  Topic Probability: {topic_prob:.4f}")
    print(f"  Action ID: {action_id}")
    print(f"  Scenario: {scenario}")
    print(f"  Day of Week: {day_of_week}")
    print(f"{'='*60}\n")
    
    results = []
    
    if model_type.lower() == 'svm' or model_type.lower() == 'both':
        if os.path.exists('svm_model.pkl') and os.path.exists('svm_scaler.pkl'):
            result, confidence, model_name = predict_svm(input_data)
            if result:
                print(f"{model_name} Prediction: {result}")
                print(f"Confidence Score: {confidence:.4f}\n")
                results.append({
                    'model': model_name,
                    'prediction': result,
                    'confidence': confidence
                })
        else:
            print("SVM model files not found. Please train the model first.")
    
    if model_type.lower() == 'deep' or model_type.lower() == 'both':
        if os.path.exists('deep_learning_model.h5') and os.path.exists('deep_learning_scaler.pkl'):
            result, probability, model_name = predict_deep_learning(input_data)
            if result:
                print(f"{model_name} Prediction: {result}")
                print(f"Probability: {probability:.4f}\n")
                results.append({
                    'model': model_name,
                    'prediction': result,
                    'confidence': probability
                })
        else:
            print("Deep Learning model files not found. Please train the model first.")
    
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python predict.py <input_file.csv> [model_type]")
        print("  python predict.py --single <topic_id> <topic_prob> <action_id> <scenario> <day_of_week> [model_type]")
        print("\nExamples:")
        print("  python predict.py sample_input.csv svm")
        print("  python predict.py sample_input.csv both")
        print("  python predict.py --single 45 0.1234 15 1 5 svm")
        print("\nModel types: 'svm', 'deep', or 'both' (default: 'svm')")
        print("\nFeature format:")
        print("  - topic_id: LDA topic ID (integer, typically 0-99)")
        print("  - topic_prob: Topic probability (float, 0.0-1.0)")
        print("  - action_id: Action ID (integer, typically 0-63)")
        print("  - scenario: Scenario number (integer, typically 1-3)")
        print("  - day_of_week: Day of week (0=Monday, 6=Sunday)")
        sys.exit(1)
    
    if sys.argv[1] == '--single':
        if len(sys.argv) < 7:
            print("Error: For single prediction, provide all 5 features")
            print("Usage: python predict.py --single <topic_id> <topic_prob> <action_id> <scenario> <day_of_week> [model_type]")
            sys.exit(1)
        
        topic_id = int(sys.argv[2])
        topic_prob = float(sys.argv[3])
        action_id = int(sys.argv[4])
        scenario = int(sys.argv[5])
        day_of_week = int(sys.argv[6])
        model_type = sys.argv[7] if len(sys.argv) > 7 else 'svm'
        
        predict_single_input(topic_id, topic_prob, action_id, scenario, day_of_week, model_type)
    
    else:
        input_file = sys.argv[1]
        model_type = sys.argv[2] if len(sys.argv) > 2 else 'svm'
        
        if not os.path.exists(input_file):
            print(f"Error: File '{input_file}' not found")
            sys.exit(1)
        
        predict_from_file(input_file, model_type)

