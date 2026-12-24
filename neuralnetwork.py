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
def build_network(n_inputs, units, dropout, learning_rate):
    network = keras.Sequential([
        keras.Input(shape=(n_inputs,)),
        layers.Dense(units, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(3, activation="softmax"),
    ])
    network.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(learning_rate), metrics=["accuracy"])
    return network

#This creates a new instance of the EarlyStopping callback for each training run, ensuring that the best weights are restored after training
def early_stopping():
    return keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True) #stops training if validation loss doesn't improve for 10 epochs

#Hyperparameter tuning, experimenting with different combinations of units, dropout rates, and learning rates to find the best model configuration
tuning_results = []
for units in [32, 64, 128]:
    for dropout in [0.0, 0.2, 0.5]:
        for learning_rate in [0.0003, 0.001, 0.01]:
            keras.utils.set_random_seed(RANDOM_STATE) #ensuring reproducibility for each hyperparameter combination
            model = build_network(A_fit.shape[1], units, dropout, learning_rate)
            model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights, callbacks=[early_stopping()], epochs=256, verbose=0)
            fit_pred = model.predict(A_fit, verbose=0).argmax(axis=1)
            val_pred = model.predict(A_val, verbose=0).argmax(axis=1)
            tuning_results.append({
                "units": units,
                "dropout": dropout,
                "learning_rate": learning_rate,
                "training_macro_f1": f1_score(target_fit.argmax(axis=1), fit_pred, average="macro"),
                "validation_macro_f1": f1_score(target_val.argmax(axis=1), val_pred, average="macro"),
            })
            print(tuning_results[-1])

#Selecting the best hyperparameter combination first
tuning_table = pd.DataFrame(tuning_results).sort_values(by="validation_macro_f1", ascending=False)
print(tuning_table.round(4).to_string(index=False))
METRICS_FOLDER = PROJECT_FOLDER / "metrics"
METRICS_FOLDER.mkdir(exist_ok=True)
tuning_table.round(4).to_csv(METRICS_FOLDER / "nn_tuning_results.csv", index=False)

best_params = int(tuning_table.iloc[0]["units"])
best_dropout = float(tuning_table.iloc[0]["dropout"])
best_learning_rate = float(tuning_table.iloc[0]["learning_rate"])
print(f"Best parameters: {best_params} units, dropout {best_dropout}, learning rate {best_learning_rate}")

#Average macro-F1 scores for each hyperparameter setting
fig, all_axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for axes, setting in zip(all_axes, ["units", "dropout", "learning_rate"]):
    avg = tuning_table.groupby(setting)[["training_macro_f1", "validation_macro_f1"]].mean()
    axes.plot(avg.index.astype(str), avg["training_macro_f1"], marker="o", label="Training")
    axes.plot(avg.index.astype(str), avg["validation_macro_f1"], marker="o", label="Validation")
    axes.set_xlabel(setting.replace("_", " "))
all_axes[0].set_ylabel("Average macro-F1 score")
all_axes[0].legend()
fig.suptitle("Neural network hyperparameter tuning results")
fig.tight_layout()
fig.savefig(FIGURES_FOLDER / "nn_hyperparameter_results.png", dpi=200)

#final training with best hyperparameters
keras.utils.set_random_seed(RANDOM_STATE) 
model = build_network(A_fit.shape[1], best_params, best_dropout, best_learning_rate)
model.summary() #describes the network to see the number of parameters and layers
trace = model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights, callbacks=[early_stopping()], epochs=256, verbose=2)

#evaluate validation data
pred = model.predict(A_val).argmax(axis=1) #most probabke class
true = target_val.argmax(axis=1)
print(classification_report(true, pred, target_names=list(CLASS_TO_NUMBER)))

#comparing with the training data to see if the model is overfitting
fit_pred = model.predict(A_fit, verbose=0).argmax(axis=1)
print(f"Training macro-F1: {f1_score(target_fit.argmax(axis=1), fit_pred, average='macro'):.3f}, " f"validation macro-F1: {f1_score(true, pred, average='macro'):.3f}")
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
plt.legend()
plt.savefig("figures/training_and_validation_loss.png", dpi=200)

# Testing amongst multiple seeds
macro_f1s, enrolled_recalls = [], []
for seed in range(5):
    keras.utils.set_random_seed(seed)  # Set before building the model

    # Building a new, untrained network for each seed
    model = build_network(A_fit.shape[1], best_params, best_dropout, best_learning_rate)
    model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights, callbacks=[early_stopping()], epochs=256, verbose=0)

    # Evaluate on validation data
    pred = model.predict(A_val, verbose=0).argmax(axis=1)
    true = target_val.argmax(axis=1)
    macro_f1s.append(f1_score(true, pred, average="macro"))
    enrolled_recalls.append(recall_score(true, pred, average=None)[1])  # 1 = Enrolled
    print(f"Seed {seed}: macro-F1 = {macro_f1s[-1]:.3f}, Enrolled recall = {enrolled_recalls[-1]:.3f}")

print(f"Macro-F1: {np.mean(macro_f1s):.3f} +/- {np.std(macro_f1s, ddof=1):.3f}")
print(f"Enrolled recall: {np.mean(enrolled_recalls):.3f} +/- {np.std(enrolled_recalls, ddof=1):.3f}")

plt.show()