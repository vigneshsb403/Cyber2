# Prediction Guide - Insider Threat Detection

This guide explains how to use the prediction script to classify single data inputs.

## Prerequisites

1. **Train the models first** by running:
   ```bash
   python pre_process_data.py ./answers ./dataset
   python merge_processed.py
   python Threatdetect-deep.py
   python SVM_Classfication.py
   ```

2. This will create the following model files:
   - `svm_model.pkl` and `svm_scaler.pkl` (SVM model)
   - `deep_learning_model.h5` and `deep_learning_scaler.pkl` (Deep Learning model)
   - `bilstm_model.h5` and `bilstm_scaler.pkl` (Bi-LSTM model)

## Input Format

Each input requires **5 features**:

1. **topic_id** (integer): LDA topic ID from content analysis (typically 0-99)
2. **topic_prob** (float): Probability of the topic (0.0-1.0)
3. **action_id** (integer): Encoded action ID (typically 0-63)
   - Format: `is_work_time * 10 + subtype`
   - is_work_time: 1 if work hours (8am-5pm), 0 otherwise
   - subtype: Encoded activity type
4. **scenario** (integer): Threat scenario number (typically 1-3)
5. **day_of_week** (integer): Day of week (0=Monday, 1=Tuesday, ..., 6=Sunday)

## Usage

### Method 1: Single Prediction (Command Line)

```bash
python predict.py --single <topic_id> <topic_prob> <action_id> <scenario> <day_of_week> [model_type]
```

**Examples:**

```bash
# Predict using SVM model
python predict.py --single 45 0.1234 15 1 5 svm

# Predict using Deep Learning model
python predict.py --single 45 0.1234 15 1 5 deep

# Predict using both models
python predict.py --single 45 0.1234 15 1 5 both
```

### Method 2: Batch Prediction from CSV File

Create a CSV file with the following columns:
```csv
topic_id,topic_prob,action_id,scenario,day_of_week
45,0.1234,15,1,5
32,0.0876,23,2,3
67,0.2156,8,1,1
```

Then run:
```bash
python predict.py sample_input.csv svm
python predict.py sample_input.csv deep
python predict.py sample_input.csv both
```

### Method 3: Programmatic Usage

```python
from predict import predict_single_input, predict_from_file

# Single prediction
results = predict_single_input(
    topic_id=45,
    topic_prob=0.1234,
    action_id=15,
    scenario=1,
    day_of_week=5,
    model_type='svm'  # or 'deep' or 'both'
)

# Batch prediction from file
results = predict_from_file('sample_input.csv', model_type='both')
```

## Sample Input Files

- `sample_input.csv`: Contains 5 example records with various feature values
- `sample_input_malicious.csv`: Contains examples that might be flagged as malicious

## Understanding the Output

The prediction script will output:
- **Prediction**: Either "Malicious" or "Normal"
- **Confidence/Probability**: A score indicating how confident the model is (higher = more confident)

### Example Output:
```
============================================================
INSIDER THREAT DETECTION - PREDICTION
============================================================

Input Features:
  Topic ID: 45
  Topic Probability: 0.1234
  Action ID: 15
  Scenario: 1
  Day of Week: 5
============================================================

SVM Prediction: Normal
Confidence Score: 0.8523

Deep Learning (LSTM-CNN) Prediction: Normal
Probability: 0.9234
```

## Feature Explanation

### Action ID Calculation
The action_id is calculated as: `is_work_time * 10 + subtype`

- **is_work_time**: 
  - 1 if activity occurred during work hours (8am-5pm)
  - 0 if outside work hours
  
- **subtype**: Encoded activity type (varies by activity category)

### Example Scenarios

**Normal behavior (Weekday, Work hours):**
- Day: 2 (Wednesday)
- Time: 10:30 AM (work hours)
- Action: File access
- Example: `action_id = 1 * 10 + 5 = 15`

**Suspicious behavior (Weekend, Off hours):**
- Day: 6 (Sunday)
- Time: 11:00 PM (non-work hours)
- Action: External email
- Example: `action_id = 0 * 10 + 7 = 7`

## Troubleshooting

1. **Model files not found**: Make sure you've trained the models first
2. **Wrong input format**: Ensure CSV has exactly 5 columns with correct names
3. **Feature values out of range**: Check that values match expected ranges

## Notes

- The SVM model is faster but less complex
- The Deep Learning model may be more accurate but requires more computation
- Both models use the same scaler, so make sure the scaler file matches the model file
- For best results, use features from the same preprocessing pipeline used during training

