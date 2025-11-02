import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load data
data = pd.read_csv('health_data.csv')

# Split data
X = data.drop('HealthRisk', axis=1)
y = data['HealthRisk']

# Encode categorical labels
y = y.replace({'Low': 0, 'Medium': 1, 'High': 2})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'health_risk_model.pkl')

print("✅ Model trained and saved successfully!")
