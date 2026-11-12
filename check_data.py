
import json
import math

with open("data.json", "r") as file:
    data = json.load(file)

label_counts = {}

for item in data:
    label = item["label"]

    if label not in label_counts:
        label_counts[label] = 0

    label_counts[label] += 1

print(label_counts)

for item in data:
    sample = item["sample"]

    if len(sample) != 42:
        print("Invalid sample found:", len(sample))

print("Dataset check complete!")

for item in data:
    if "label" not in item or "sample" not in item:
        print("Invalid record found:", item)

print("Required fields check complete!")

for item in data:
    for value in item["sample"]:
        if not isinstance(value, (int, float)):
            print("Invalid coordinate:", value)

print("Coordinate type check complete!")

for item in data:
    for value in item["sample"]:
        if isinstance(value, (int, float)) and not math.isfinite(value):
            print("Non-finite coordinate found:", value)

print("Finite coordinate check complete!")

X = []
y = []

for item in data:
    X.append(item["sample"])
    y.append(item["label"])

print("Number of rows in X:", len(X))
print("Number of labels in y:", len(y))
print("Coordinates in first row:", len(X[0]))