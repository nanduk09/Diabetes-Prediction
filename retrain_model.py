import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# -----------------------
# Step 1: Load the dataset
# -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "diabetes.csv")

try:
    data = pd.read_csv(csv_path)
except FileNotFoundError:
    print(f"Error: CSV file not found at {csv_path}")
    exit()

# -----------------------
# Step 2: Split features and target
# -----------------------
X = data.drop("Outcome", axis=1)  # replace 'Outcome' with your target column if different
y = data["Outcome"]

# -----------------------
# Step 3: Train/test split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------
# Step 4: Train RandomForest
# -----------------------
classifier = RandomForestClassifier(n_estimators=100, random_state=42)
classifier.fit(X_train, y_train)

# -----------------------
# Step 5: Save the trained model
# -----------------------
model_path = os.path.join(BASE_DIR, "diabetes-prediction-rfc-model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(classifier, f)

print(f"Model retrained and saved to {model_path}")
