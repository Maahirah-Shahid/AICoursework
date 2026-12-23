from preprocessing import *
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
keras.utils.set_random_seed(RANDOM_STATE) #make sure random seed is same as RANDOM_STATE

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

#building network
model = keras.Sequential([
    keras.Input(shape=(A_fit.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(3, activation="softmax"),
])
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
trace = model.fit(A_fit, target_fit, validation_data=(A_val, target_val), callbacks=[stop], epochs=256, verbose=2)

#evaluate validation data
pred = model.predict(A_val).argmax(axis=1) #most probabke class
true = target_val.argmax(axis=1)
print(classification_report(true, pred, target_names=list(CLASS_TO_NUMBER)))
print(confusion_matrix(true, pred)) #rows=true, columns=predicted

#generating plot learning curves
plt.plot(trace.history["loss"], label="Training")
plt.plot(trace.history["val_loss"], label="Validation")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("Training and Validation Loss")
#plt.savefig("figures/training_and_validation_loss") #commented out as I'm still experimenting and don't want to save any figures yet
plt.legend()
plt.show()
