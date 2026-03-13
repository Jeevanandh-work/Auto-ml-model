import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from flaml import AutoML

# Load the dataset
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# Initialize AutoML
automl = AutoML()

# Settings: This tells AutoML to stop after EXACTLY 30 seconds
settings = {
    "time_budget": 30,  # in seconds
    "metric": 'accuracy',
    "task": 'classification',
    "log_file_name": 'iris_automl.log',
}

print("Starting FLAML AutoML... (This will finish in 30 seconds)")
automl.fit(X_train=X_train, y_train=y_train, **settings)

# Results
print("-" * 30)
print(f"Best algorithm found: {automl.best_estimator}")
print(f"Best hyperparameter config: {automl.best_config}")
print(f"Best accuracy on validation data: {1 - automl.best_loss:.4f}")

# Predict and final accuracy
predictions = automl.predict(X_test)
print(f"Test Set Accuracy: {accuracy_score(y_test, predictions):.4f}")
print("-" * 30)
