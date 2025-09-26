import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import os
import numpy as np

# --- Configuration ---
FILE_NAME = 'data.csv' 
RANDOM_SEED = 42
TEST_SIZE = 0.3

# Column names for the Breast Cancer Wisconsin dataset (32 columns)
column_names = ['ID', 'Diagnosis', 'Radius_mean', 'Texture_mean', 'Perimeter_mean', 'Area_mean', 'Smoothness_mean',
                'Compactness_mean', 'Concavity_mean', 'Concave_points_mean', 'Symmetry_mean', 'Fractal_dimension_mean',
                'Radius_se', 'Texture_se', 'Perimeter_se', 'Area_se', 'Smoothness_se', 'Compactness_se',
                'Concavity_se', 'Concave_points_se', 'Symmetry_se', 'Fractal_dimension_se', 'Radius_worst',
                'Texture_worst', 'Perimeter_worst', 'Area_worst', 'Smoothness_worst', 'Compactness_worst',
                'Concavity_worst', 'Concave_points_worst', 'Symmetry_worst', 'Fractal_dimension_worst']

print(f"Starting Task 4: Logistic Regression Classification using {FILE_NAME}")

# =================================================================
# 1. Load and Preprocess Data (MANUAL LOADING FIX)
# =================================================================

if not os.path.exists(FILE_NAME):
    print(f"\n--- ERROR ---")
    print(f"Dataset file '{FILE_NAME}' not found. Please place the file in the current directory.")
    exit()

# >>>>>>>>>>>> CRITICAL FIX: MANUALLY READ AND SPLIT THE FILE <<<<<<<<<<<<
raw_data = []
# REPLACE THE EMPTY STRING ' ' WITH YOUR EXACT DELIMITER (e.g., ',' or ';')
DELIMITER = ',' 
try:
    with open(FILE_NAME, 'r') as f:
        for line in f:
            # Check for standard missing value '?' or empty fields and replace with NaN
            row = [None if x.strip() == '?' or x.strip() == '' else x.strip() for x in line.split(DELIMITER)]
            if len(row) == len(column_names): # Ensure row has 32 columns
                raw_data.append(row)
except Exception as e:
    print(f"Error reading file manually: {e}. Check file encoding.")
    exit()
    
# Convert the list of lists into a DataFrame
data = pd.DataFrame(raw_data, columns=column_names)
# >>>>>>>>>>>>>>>>>>>>>>>>> END OF MANUAL FIX <<<<<<<<<<<<<<<<<<<<<<<<<<<

# Preprocessing
data = data.drop('ID', axis=1) # Drop the non-predictive ID column

# --- DATA CLEANING ---
# 1. Strip ALL whitespace from ALL columns (just in case, though the manual fix should cover it)
for col in data.columns:
    if data[col].dtype == object:
        data[col] = data[col].astype(str).str.strip()

# 2. Encode Target: M (Malignant) = 1, B (Benign) = 0
data['Diagnosis'] = data['Diagnosis'].map({'M': 1, 'B': 0})

# 3. Force all FEATURE columns to numeric, coercing any errors to NaN.
for col in data.columns.drop('Diagnosis'):
    data[col] = pd.to_numeric(data[col], errors='coerce')
    
# 4. Drop any remaining rows with NaN values.
print(f"Initial dataset size: {data.shape[0]} rows")
data.dropna(inplace=True)
print(f"Cleaned dataset size: {data.shape[0]} rows")

# Check if the cleaning was successful
if data.shape[0] == 0:
    print("\nFATAL ERROR: The data file is severely corrupted or the DELIMITER is still wrong.")
    exit()

# Separate Features and Target
X = data.drop('Diagnosis', axis=1) # Features
y = data['Diagnosis']             # Target

print(f"Dataset loaded. Final Shape: {X.shape}")

# =================================================================
# 2. Train/Test Split and Standardize Features
# =================================================================

# Split the data, stratified to keep class proportions
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
)

# Standardize features (Scaling)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Data split (70/30) and features standardized.")

# =================================================================
# 3. Fit a Logistic Regression Model
# =================================================================

model = LogisticRegression(random_state=RANDOM_SEED)
model.fit(X_train_scaled, y_train)

# Get predictions and probabilities
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] # Probability of the positive class (1=Malignant)

print("\nLogistic Regression Model Trained Successfully.")

# =================================================================
# 4. Evaluate with Confusion Matrix, Precision, Recall, ROC-AUC
# =================================================================

print("\n--- Model Evaluation (Default Threshold = 0.5) ---")

cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix:\n{cm}")

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)

print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

# =================================================================
# 5. Tune Threshold and Explain Sigmoid Function
# =================================================================

# --- Sigmoid Explanation ---
print("\n--- Sigmoid Function Explanation ---")
print("The **Sigmoid Function** maps the model's linear output into a **probability**")
print("between 0 and 1. The formula is: $P(y=1|X) = \\frac{1}{1 + e^{-(linear~output)}}$.")

# --- ROC Curve Plotting (Threshold Tuning Visualization) ---
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR / Recall)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()

# --- Threshold Tuning Example (Prioritizing Recall) ---
new_threshold = 0.3
y_pred_tuned = (y_pred_proba >= new_threshold).astype(int)

print(f"\n--- Model Evaluation (Tuned Threshold = {new_threshold}) ---")
tuned_recall = recall_score(y_test, y_pred_tuned)
tuned_precision = precision_score(y_test, y_pred_tuned)

print(f"Recall at {new_threshold}: {tuned_recall:.4f}")
print(f"Precision at {new_threshold}: {tuned_precision:.4f}")