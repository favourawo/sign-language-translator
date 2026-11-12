# import joblib

# model = joblib.load("sign_model.pkl")

# print("Saved model loaded successfully!")
# print("Model classes:", model.classes_)
import json
import joblib

model = joblib.load("sign_model.pkl")

with open("data.json", "r") as file:
    data = json.load(file)

sample = data[0]["sample"]

prediction = model.predict([sample])

print("Predicted sign:", prediction[0])
print("Actual sign:", data[0]["label"])