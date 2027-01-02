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
import numpy as np
from tensorflow.keras import layers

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
    "Decision tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE), #untuned as this is a simple decision tree to compare to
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

#without semester 2 grades
print("\n--- Without semester 2 ---")
X2, y2 = get_X_y(load_data(), drop_semester_2=True)
X_train2, X_test2, y_train2, y_test2 = split_data(X2, y2) #same students as before
predictions2 = {}

#baselines
for name, classifier in baselines.items():
    pipeline = Pipeline([("prep", make_preprocessor(X_train2)), ("model", classifier)])
    scores = cross_val_score(pipeline, X_train2, y_train2, cv=CV_FOLDS, scoring="f1_macro")
    print(f"{name}: cross-validated macro-F1 = {scores.mean():.3f} (SD {scores.std():.3f})")
    predictions2[name] = pipeline.fit(X_train2, y_train2).predict(X_test2)

#random forest
forest2 = make_random_forest(X_train2, **forest_settings)
predictions2["Random forest"] = forest2.fit(X_train2, y_train2).predict(X_test2)

#neural network, same network and training settings as neuralnetwork.py, repeated because importing file would rerun all its experiments
X_fit2, X_val2, y_fit2, y_val2 = train_test_split(X_train2, y_train2, test_size=0.2, stratify=y_train2, random_state=RANDOM_STATE)
prep2 = make_preprocessor(X_fit2)
A_fit2 = prep2.fit_transform(X_fit2)
A_val2 = prep2.transform(X_val2)
best = pd.read_csv(PROJECT_FOLDER / "metrics" / "nn_tuning_results.csv").iloc[0] #best settings from tuning
fit_numbers = labels_to_numbers(y_fit2).to_numpy()
counts = np.bincount(fit_numbers)
weights = {i: len(fit_numbers) / (3 * counts[i]) for i in range(3)} #class weights

keras.utils.set_random_seed(RANDOM_STATE)
network2 = keras.Sequential([
    keras.Input(shape=(A_fit2.shape[1],)),
    layers.Dense(int(best["units"]), activation="relu"),
    layers.Dropout(float(best["dropout"])),
    layers.Dense(3, activation="softmax"),
])
network2.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(float(best["learning_rate"])))
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
network2.fit(A_fit2, keras.utils.to_categorical(fit_numbers, 3),
             validation_data=(A_val2, keras.utils.to_categorical(labels_to_numbers(y_val2), 3)),
             class_weight=weights, callbacks=[stop], epochs=256, verbose=0)
numbers2 = network2.predict(prep2.transform(X_test2), verbose=0).argmax(axis=1)
predictions2["Neural network"] = pd.Series(numbers2).map(dict(enumerate(CLASS_NAMES))).to_numpy()

#compare
rows2 = []
for name, pred in predictions2.items():
    precision, recall, f1, support = precision_recall_fscore_support(y_test2, pred, labels=CLASS_NAMES, zero_division=0)
    rows2.append({"model": name, "accuracy": accuracy_score(y_test2, pred), "macro_precision": precision.mean(), "macro_recall": recall.mean(), "macro_f1": f1.mean(), "enrolled_recall": recall[1]})
    print(f"\n{name}")
    print(classification_report(y_test2, pred, labels=CLASS_NAMES, zero_division=0))
table2 = pd.DataFrame(rows2).round(3)
print(table2.to_string(index=False))
table2.to_csv("metrics/final_test_comparison_without_sem2.csv", index=False)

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

#confusion matrices without semester 2
figure2, axes2 = plt.subplots(1, 2, figsize=(11, 4.5))
#random forest
ConfusionMatrixDisplay.from_predictions(y_test2, predictions2["Random forest"], labels=CLASS_NAMES, cmap="Blues", ax=axes2[0], colorbar=False)
axes2[0].set_title("Random forest (without semester 2 grades)")
#neural network
ConfusionMatrixDisplay.from_predictions(y_test2, predictions2["Neural network"], labels=CLASS_NAMES, cmap="Blues", ax=axes2[1], colorbar=False)
axes2[1].set_title("Neural network (without semester 2 grades)")
figure2.tight_layout()
figure2.savefig("figures/final_confusion_matrices_without_sem2.png", dpi=200)
plt.show()