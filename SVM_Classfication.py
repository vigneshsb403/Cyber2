import pandas as pd
import numpy as np
import os
import glob
from sklearn import svm
from sklearn.ensemble import IsolationForest
import time
import joblib

from sklearn.metrics import precision_score, accuracy_score, f1_score, roc_curve, auc,confusion_matrix,recall_score
from sklearn import metrics
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

import warnings 
warnings.filterwarnings(action= 'ignore')



df = pd.read_csv('./dataset.csv')
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lsvc = LinearSVC()

lsvc.fit(X_train_scaled, y_train)

predictions = lsvc.predict(X_test_scaled)

target_names = ['no', 'yes']
print(" Results for Linear SVM classifier")

print(classification_report(y_test, predictions, target_names=target_names))

# Save the model and scaler for prediction
joblib.dump(lsvc, 'svm_model.pkl')
joblib.dump(scaler, 'svm_scaler.pkl')
print("\nModel and scaler saved successfully!")
print("Files saved: svm_model.pkl, svm_scaler.pkl")









