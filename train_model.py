import json
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import joblib

with open("data.json", "r") as file:
    data = json.load(file)

X = []
y = []

for item in data:
    X.append(item["sample"])
    y.append(item["label"])

print("Number of samples:", len(X))
print("Number of labels:", len(y))
print("First label:", y[0])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train, y_train)

print("Model training complete!")


predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model accuracy:", accuracy)

joblib.dump(model, "sign_model.pkl")

print("Model saved successfully!")