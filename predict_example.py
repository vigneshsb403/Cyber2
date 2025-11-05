#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Example script demonstrating how to use the prediction functionality
Run this after training the models to test predictions
"""

from predict import predict_single_input, predict_from_file

def example_single_prediction():
    """Example of single prediction"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Single Prediction")
    print("="*70)
    
    # Example: Suspicious activity on weekend
    # topic_id=45, topic_prob=0.1234, action_id=15, scenario=1, day_of_week=5 (Saturday)
    results = predict_single_input(
        topic_id=45,
        topic_prob=0.1234,
        action_id=15,
        scenario=1,
        day_of_week=5,  # Saturday
        model_type='both'  # Use both SVM and Deep Learning
    )
    
    return results


def example_batch_prediction():
    """Example of batch prediction from CSV file"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Batch Prediction from CSV File")
    print("="*70)
    
    try:
        results = predict_from_file('sample_input.csv', model_type='both')
        return results
    except FileNotFoundError:
        print("Error: sample_input.csv not found. Please create it first.")
        return None


def example_custom_values():
    """Example with custom suspicious values"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Custom Suspicious Activity")
    print("="*70)
    
    # Example suspicious values:
    # - High topic probability (0.4567)
    # - Weekend (day_of_week=6 = Sunday)
    # - Scenario 1 (known threat scenario)
    results = predict_single_input(
        topic_id=78,
        topic_prob=0.4567,  # Higher probability
        action_id=45,
        scenario=1,
        day_of_week=6,  # Sunday
        model_type='both'
    )
    
    return results


if __name__ == "__main__":
    print("\n" + "="*70)
    print("INSIDER THREAT DETECTION - PREDICTION EXAMPLES")
    print("="*70)
    
    # Run examples
    example_single_prediction()
    example_batch_prediction()
    example_custom_values()
    
    print("\n" + "="*70)
    print("Examples completed!")
    print("="*70)
    print("\nTo make your own predictions:")
    print("  1. Use: python predict.py --single <topic_id> <topic_prob> <action_id> <scenario> <day_of_week>")
    print("  2. Or create a CSV file and use: python predict.py <filename>.csv")
    print("  3. Or import predict functions in your own Python script")
    print("="*70 + "\n")

