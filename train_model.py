"""
Standalone Python script to train and evaluate the Bernoulli Naive Bayes model
on dataset.csv and display classification metrics.
"""

import csv
import math


def load_dataset(filepath):
    with open(filepath, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        features = [col for col in reader.fieldnames if col != "disease"]
        rows = list(reader)
    return rows, features


class BernoulliNaiveBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.classes = []
        self.features = []
        self.class_priors = {}
        self.feature_log_probs = {}
        self.complement_log_probs = {}

    def fit(self, records, features):
        self.features = features
        class_counts = {}
        feature_counts = {}

        for row in records:
            label = row["disease"]
            if label not in class_counts:
                class_counts[label] = 0
                feature_counts[label] = {f: 0 for f in features}
            class_counts[label] += 1
            for f in features:
                if int(row[f]) == 1:
                    feature_counts[label][f] += 1

        self.classes = sorted(class_counts.keys())
        total = len(records)

        for cls in self.classes:
            c_count = class_counts[cls]
            self.class_priors[cls] = math.log(c_count / total)
            self.feature_log_probs[cls] = {}
            self.complement_log_probs[cls] = {}
            denom = c_count + 2 * self.alpha
            for f in features:
                p1 = (feature_counts[cls][f] + self.alpha) / denom
                p0 = 1.0 - p1
                self.feature_log_probs[cls][f] = math.log(p1)
                self.complement_log_probs[cls][f] = math.log(p0)

    def predict(self, row):
        best_cls = None
        best_score = -float("inf")
        for cls in self.classes:
            score = self.class_priors[cls]
            for f in self.features:
                if int(row[f]) == 1:
                    score += self.feature_log_probs[cls][f]
                else:
                    score += self.complement_log_probs[cls][f]
            if score > best_score:
                best_score = score
                best_cls = cls
        return best_cls


if __name__ == "__main__":
    rows, features = load_dataset("dataset.csv")

    # 80/20 train-test split matching the web application
    train_data = [r for i, r in enumerate(rows) if i % 5 != 0]
    test_data = [r for i, r in enumerate(rows) if i % 5 == 0]

    model = BernoulliNaiveBayes(alpha=1.0)
    model.fit(train_data, features)

    correct = sum(1 for r in test_data if model.predict(r) == r["disease"])
    accuracy = (correct / len(test_data)) * 100

    print(f"Total Samples : {len(rows)}")
    print(f"Train Samples : {len(train_data)}")
    print(f"Test Samples  : {len(test_data)}")
    print(f"Features      : {len(features)} binary symptom indicators")
    print(f"Classes       : {len(model.classes)} conditions")
    print(f"Test Accuracy : {accuracy:.2f}% ({correct}/{len(test_data)})")
