from preprocessing import *
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
keras.utils.set_random_seed(RANDOM_STATE) #make sure random seed is same as RANDOM_STATE
import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.metrics import ConfusionMatrixDisplay

#load data and split
X, y = get_X_y(load_data())
X_train, X_test, y_train, y_test = split_data(X, y) 
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE)

#prepartions
prep = make_preprocessor(X_fit)
A_fit, A_val = prep.fit_transform(X_fit), prep.transform(X_val)
#converting labels to numbers (using preprocessing class) so that testing can work with numerical values
target_fit = keras.utils.to_categorical(labels_to_numbers(y_fit), 3)
target_val = keras.utils.to_categorical(labels_to_numbers(y_val), 3)

#Calculating class weights to handle class imbalance
def balanced_weights(labels):
    """n.o students / (n.o classes * n.o students in class)"""
    counts = labels_to_numbers(labels).value_counts()
    return {number: float(len(labels) / (3 * counts[number])) for number in [0, 1, 2]}

class_weights = balanced_weights(y_fit)
print("Class weights:", class_weights)

#building network
model = keras.Sequential([
    keras.Input(shape=(A_fit.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(3, activation="softmax"),
])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
trace = model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights, callbacks=[stop], epochs=256, verbose=2)

#evaluate validation data
pred = model.predict(A_val).argmax(axis=1) #most probabke class
true = target_val.argmax(axis=1)
print(classification_report(true, pred, target_names=list(CLASS_TO_NUMBER)))
print(confusion_matrix(true, pred)) #rows=true, columns=predicted

#Confusion Matrix Plot
ConfusionMatrixDisplay.from_predictions(true, pred, display_labels=list(CLASS_TO_NUMBER), cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("figures/nn_confusion_matrix.png", dpi=200)

#generating plot learning curves
plt.figure() #new figure to not overwrite the confusion matrix
plt.plot(trace.history["loss"], label="Training")
plt.plot(trace.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("Training and Validation Loss")
#plt.savefig("figures/training_and_validation_loss") #commented out as I'm still experimenting and don't want to save any figures yet
plt.legend()
plt.show()

# Testing amongst multiple seeds
macro_f1s, enrolled_recalls = [], []
for seed in range(5):
    keras.utils.set_random_seed(seed)  # Set before building the model

    # Building a new, untrained network for each seed
    model = keras.Sequential([
        keras.Input(shape=(A_fit.shape[1],)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights,
              callbacks=[stop], epochs=256, verbose=0)

    # Evaluate on validation data
    pred = model.predict(A_val, verbose=0).argmax(axis=1)
    true = target_val.argmax(axis=1)
    macro_f1s.append(f1_score(true, pred, average="macro"))
    enrolled_recalls.append(recall_score(true, pred, average=None)[1])  # 1 = Enrolled
    print(f"Seed {seed}: macro-F1 = {macro_f1s[-1]:.3f}, Enrolled recall = {enrolled_recalls[-1]:.3f}")

print(f"Macro-F1: {np.mean(macro_f1s):.3f} +/- {np.std(macro_f1s, ddof=1):.3f}")
print(f"Enrolled recall: {np.mean(enrolled_recalls):.3f} +/- {np.std(enrolled_recalls, ddof=1):.3f}")