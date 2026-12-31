"""
Neural Network (MLP) for predicting student outcomes.
Builds and trains a network on data from preprocessing.py, using class weights for imbalance and early stopping to limit overfitting. 
Tunes units, dropout and learning rate on the validation set. 
5-fold cross validation checks with different seeds, less training data and added noise in the data to see if the model works well when the data has small errors.
Test set is not used in this file.
"""
from preprocessing import *
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
keras.utils.set_random_seed(RANDOM_STATE)
import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold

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
def build_network(n_inputs, units, dropout_rate, learning_rate):
    network = keras.Sequential([
        keras.Input(shape=(n_inputs,)),
        layers.Dense(units, activation="relu"),
        layers.Dropout(dropout_rate),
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
    for dropout_rate in [0.0, 0.2, 0.5]:
        for learning_rate in [0.0003, 0.001, 0.01]:
            keras.utils.set_random_seed(RANDOM_STATE) #ensuring reproducibility for each hyperparameter combination
            model = build_network(A_fit.shape[1], units, dropout_rate, learning_rate)
            model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights, callbacks=[early_stopping()], epochs=256, verbose=0)
            fit_pred = model.predict(A_fit, verbose=0).argmax(axis=1)
            val_pred = model.predict(A_val, verbose=0).argmax(axis=1)
            tuning_results.append({
                "units": units,
                "dropout_rate": dropout_rate,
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
best_dropout_rate = float(tuning_table.iloc[0]["dropout_rate"])
best_learning_rate = float(tuning_table.iloc[0]["learning_rate"])
print(f"Best parameters: {best_params} units, dropout rate {best_dropout_rate}, learning rate {best_learning_rate}")

#Average macro-F1 scores for each hyperparameter setting
fig, all_axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for axes, setting in zip(all_axes, ["units", "dropout_rate", "learning_rate"]):
    avg = tuning_table.groupby(setting)[["training_macro_f1", "validation_macro_f1"]].mean()
    axes.plot(avg.index.astype(str), avg["training_macro_f1"], marker="o", label="Training")
    axes.plot(avg.index.astype(str), avg["validation_macro_f1"], marker="o", label="Validation")
    axes.set_xlabel(setting.replace("_", " ").capitalize())
all_axes[0].set_ylabel("Average macro-F1 score")
all_axes[0].legend()
fig.suptitle("Neural network hyperparameter tuning results")
fig.tight_layout()
fig.savefig(FIGURES_FOLDER / "nn_hyperparameter_results.png", dpi=200)

#Comparing the network with and without class weights
weights_results = []
for name, weights in [("Without class weights", None), ("With class weights", class_weights)]:
    keras.utils.set_random_seed(RANDOM_STATE)
    model = build_network(A_fit.shape[1], 64, 0.2, 0.001)
    model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=weights,callbacks=[early_stopping()], epochs=256, verbose=0)
    val_pred = model.predict(A_val, verbose=0).argmax(axis=1)
    val_true = target_val.argmax(axis=1)
    recalls = recall_score(val_true, val_pred, average=None) #one recall for each class (Dropout, Enrolled and Graduate)
    weights_results.append({
        "experiment": name,
        "validation_macro_f1": f1_score(val_true, val_pred, average="macro"),
        "dropout_recall": recalls[0],
        "enrolled_recall": recalls[1],
        "graduate_recall": recalls[2],
    })
weights_table = pd.DataFrame(weights_results).round(4)
print(weights_table.to_string(index=False))
weights_table.to_csv(METRICS_FOLDER / "nn_class_weights.csv", index=False)

#final training with best hyperparameters
keras.utils.set_random_seed(RANDOM_STATE) 
model = build_network(A_fit.shape[1], best_params, best_dropout_rate, best_learning_rate)
model.summary() #describes the network to see the number of parameters and layers
trace = model.fit(A_fit, target_fit, validation_data=(A_val, target_val), class_weight=class_weights, callbacks=[early_stopping()], epochs=256, verbose=2)

model.save(PROJECT_FOLDER / "nn_model.h5") #saving the trained model for later use in the testing phase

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

#5K fold cross validation for final settings
def cross_validation(features, labels, seed=RANDOM_STATE, shuffle_folds=False, fraction=1.0):
    if shuffle_folds:
        folds = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed) #this makes different folds for each seed
    else:
        folds = StratifiedKFold(CV_FOLDS) #makes the same folds

    fold_f1_scores, fold_enrolled_recalls = [], []
    for train_index, val_index in folds.split(features, labels):
        train_index = train_index[: int(len(train_index) * fraction)]  #leaves out a fraction of the training data to test robustness
        fold_X, fold_y = features.iloc[train_index], labels.iloc[train_index]

        #preprocessing for each fold
        fold_prep = make_preprocessor(fold_X)
        fold_A = fold_prep.fit_transform(fold_X)
        fold_target = keras.utils.to_categorical(labels_to_numbers(fold_y), 3)

        #new network model fortraining the model for each fold
        keras.utils.set_random_seed(seed)
        network = build_network(fold_A.shape[1], best_params, best_dropout_rate, best_learning_rate)

        network.fit(fold_A, fold_target, validation_split=0.2, class_weight=balanced_weights(fold_y), callbacks=[early_stopping()], epochs=256, verbose=0) #20% of the training data used for validation within each fold


        fold_pred = network.predict(fold_prep.transform(features.iloc[val_index]), verbose=0).argmax(axis=1)
        fold_true = labels_to_numbers(labels.iloc[val_index])
        fold_f1_scores.append(f1_score(fold_true, fold_pred, average="macro"))
        fold_enrolled_recalls.append(recall_score(fold_true, fold_pred, average=None)[1])
    return np.mean(fold_f1_scores), np.std(fold_f1_scores), np.mean(fold_enrolled_recalls)

robustness_results = []
def store_results(experiment, scores):
    macro_f1, spread, enrolled_recall = scores
    print(f"{experiment}: macro-F1 = {macro_f1:.3f} (SD {spread:.3f}), Enrolled recall = {enrolled_recall:.3f}")
    robustness_results.append({"experiment": experiment, "macro_f1_mean": round(macro_f1, 4), "macro_f1_sd": round(spread, 4), "enrolled_recall_mean": round(enrolled_recall, 4)})

store_results("5-Fold Cross Validation", cross_validation(X_train, y_train))


# Testing amongst multiple seeds
macro_f1_scores, enrolled_recalls = [], []
for seed in range(5):
    seed_f1, seed_sd, seed_recall = cross_validation(X_train, y_train, seed=seed, shuffle_folds=True)
    macro_f1_scores.append(seed_f1)
    enrolled_recalls.append(seed_recall)
    print(f"seed {seed}: macro-F1 = {seed_f1:.3f}, Enrolled recall = {seed_recall:.3f}")
store_results("Average of 5 seeds", (np.mean(macro_f1_scores), np.std(macro_f1_scores), np.mean(enrolled_recalls)))

#Adding noise to the data
def add_noise(features, noise_level):
    noisy_features = features.copy()
    random_generator = np.random.default_rng(RANDOM_STATE)

    for column in NUMERICAL_COLS:
        noise = random_generator.normal(0, noise_level * features[column].std(), size=len(features))
        noisy_features[column] = features[column] + noise
    return noisy_features

for noise_level in [0.05, 0.1, 0.25, 0.5]:
    store_results(f"Noise level {noise_level}", cross_validation(add_noise(X_train, noise_level), y_train))

#Leaving out a part of the training data
for fraction in [0.5, 0.75]:
    store_results(f"{int(fraction * 100)}% of training data", cross_validation(X_train, y_train, fraction=fraction))

#Using only the first semester, to see how well an earlier warning would work
X_sem1, y_sem1 = get_X_y(load_data(), drop_semester_2=True)
X_sem1_train, X_sem1_test, y_sem1_train, y_sem1_test = split_data(X_sem1, y_sem1)
store_results("First semester only", cross_validation(X_sem1_train, y_sem1_train))

#Saving all the robustness results
pd.DataFrame(robustness_results).to_csv(METRICS_FOLDER / "nn_robustness.csv", index=False)

plt.show()