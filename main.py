
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

print("=" * 55)
print(" PREDICTIVE MAINTENANCE SYSTEM")
print("=" * 55)


print("\n[1] Loading dataset...")

dataset = fetch_ucirepo(id=601)
X = dataset.data.features
y = dataset.data.targets

df = pd.concat([X, y], axis=1)

print("Dataset loaded successfully!")
print("Total records:", len(df))
print("Total columns:", len(df.columns))


print("\n[2] Failure analysis")

target = "Machine failure"

print(df[target].value_counts().rename(
    index={0: "No Failure", 1: "Failure"}
))

print("\nMissing values:", int(df.isnull().sum().sum()))

failure_rate = df[target].mean() * 100
print(f"Failure rate: {failure_rate:.2f}%")


df[target].value_counts().sort_index().plot(
    kind="bar",
    title="Machine Failure Distribution",
    xlabel="0 = No Failure, 1 = Failure",
    ylabel="Number of Records"
)
plt.tight_layout()
plt.show()


print("\n[3] Preparing machine learning data")


feature_columns = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]


X = df[feature_columns].copy()
y = df[target].astype(int)

categorical_features = ["Type"]

numeric_features = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]


preprocessor = ColumnTransformer([
    (
        "type_encoder",
        OneHotEncoder(handle_unknown="ignore"),
        categorical_features
    ),
    ("numeric", "passthrough", numeric_features)
])


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Train Random Forest model
print("\n[4] Training Random Forest model...")

model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        RandomForestClassifier(
            n_estimators=150,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )
])

model.fit(X_train, y_train)
print("Model training completed!")


print("\n[5] Model evaluation")

predictions = model.predict(X_test)

print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.4f}")

print("\nDetailed classification report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["No Failure", "Failure"],
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    predictions,
    display_labels=["No Failure", "Failure"]
)
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.show()


print("\n[6] Sample machine prediction")

sample = X_test.iloc[[0]]
predicted_class = int(model.predict(sample)[0])
probability = model.predict_proba(sample)[0][1]

print("\nMachine sensor readings:")
print(sample.to_string(index=False))

print("\nPredicted class:",
      "Failure" if predicted_class == 1 else "No Failure")
print(f"Model-estimated failure probability: {probability:.2%}")

print("\nNote: This is a model prediction, not a guarantee.")
print("\nProject prototype completed successfully!")
