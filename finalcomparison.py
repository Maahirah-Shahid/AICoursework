import json
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow import keras
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay, classification_report
from preprocessing import *
from random_forest import make_random_forest, BEST_SETTINGS_FILE

#load data and split
X, y = get_X_y(load_data())
X_train, X_test, y_train, y_test = split_data(X, y)

#preparations
CLASS_NAMES = list(CLASS_TO_NUMBER) 
predictions = {}

#baselines, same as baseline.py, plus decision tree
baselines = {
    "Majority class": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Perceptron": Perceptron(max_iter=40, tol=0.001, eta0=1, random_state=RANDOM_STATE),
    "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
}
for name, classifier in baselines.items():
    pipeline = Pipeline([("prep", make_preprocessor(X_train)), ("model", classifier)])
    scores = cross_val_score(pipeline, X_train, y_train, cv=CV_FOLDS, scoring="f1_macro")
    print(f"{name}: cross-validated macro-F1 = {scores.mean():.3f} (SD {scores.std():.3f})")
    predictions[name] = pipeline.fit(X_train, y_train).predict(X_test)

#random forest, using random_forest.py
with open(BEST_SETTINGS_FILE) as settings_file:
    forest_settings = json.load(settings_file)
forest = make_random_forest(X_train, **forest_settings)
predictions["Random forest"] = forest.fit(X_train, y_train).predict(X_test)

#neural network
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE) #preprocessor needs to be fitted on same students as during training
prep = make_preprocessor(X_fit).fit(X_fit)
network = keras.models.load_model(PROJECT_FOLDER / "nn_model.h5", compile=False)
numbers = network.predict(prep.transform(X_test), verbose=0).argmax(axis=1)
predictions["Neural network"] = pd.Series(numbers).map(dict(enumerate(CLASS_NAMES))).to_numpy()

#compare
rows = []
for name, pred in predictions.items():
    precision, recall, f1, support = precision_recall_fscore_support(y_test, pred, labels=CLASS_NAMES, zero_division=0)
    rows.append({"model": name, "accuracy": accuracy_score(y_test, pred), "macro_precision": precision.mean(), "macro_recall": recall.mean(), "macro_f1": f1.mean(), "enrolled_recall": recall[1]})
    print(f"\n{name}")
    print(classification_report(y_test, pred, labels=CLASS_NAMES, zero_division=0))
table = pd.DataFrame(rows).round(3)
print(table.to_string(index=False))
table.to_csv("metrics/final_test_comparison.csv", index=False)

#confusion matrices
figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
#random forest
ConfusionMatrixDisplay.from_predictions(y_test, predictions["Random forest"], labels=CLASS_NAMES, cmap="Blues", ax=axes[0], colorbar=False)
axes[0].set_title("Random forest (test set)")
#neural network
ConfusionMatrixDisplay.from_predictions(y_test, predictions["Neural network"], labels=CLASS_NAMES, cmap="Blues", ax=axes[1], colorbar=False)
axes[1].set_title("Neural network (test set)")
figure.tight_layout()
figure.savefig("figures/final_confusion_matrices.png", dpi=200)
plt.show()