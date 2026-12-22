# Baseline models for comparison with the random forest and neural network models

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import cross_val_score

from preprocessing import load_data, get_X_y, split_data, make_preprocessor, RANDOM_STATE, CV_FOLDS

df = load_data()
X, y = get_X_y(df)
X_train, X_test, y_train, y_test = split_data(X, y)
#print(X_train.shape)

dummy = DummyClassifier(strategy="most_frequent")
dummy_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", dummy)])
scores = cross_val_score(dummy_pipe, X_train, y_train, cv=CV_FOLDS, scoring="f1_macro")
print("Dummy:", scores.mean())

logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
logreg_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", logreg)])
scores2 = cross_val_score(logreg_pipe, X_train, y_train, cv=CV_FOLDS, scoring="f1_macro")
print("Logistic Regression:", scores2.mean())

perceptron = Perceptron(max_iter=40, tol=0.001, eta0=1, random_state=RANDOM_STATE)
perceptron_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", perceptron)])
scores3 = cross_val_score(perceptron_pipe, X_train, y_train, cv=CV_FOLDS, scoring="f1_macro")
print("Perceptron:", scores3.mean())
