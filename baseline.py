# Baseline models for comparison with the random forest and neural network models
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import cross_val_score
from preprocessing import load_data, get_X_y, split_data, make_preprocessor, RANDOM_STATE, CV_FOLDS

def score_model(model, X_train, y_train):
    pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=CV_FOLDS, scoring="f1_macro")
    return scores.mean()

df = load_data()
X, y = get_X_y(df)
X_train, X_test, y_train, y_test = split_data(X, y)
#print(X_train.shape)

dummy = DummyClassifier(strategy="most_frequent")
print("Dummy:", score_model(dummy, X_train, y_train))

logreg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
print("Logistic Regression:", score_model(logreg, X_train, y_train))

perceptron = Perceptron(max_iter=40, tol=0.001, eta0=1, random_state=RANDOM_STATE)
print("Perceptron:", score_model(perceptron, X_train, y_train))

# without semester 2 grades
X2, y2 = get_X_y(df, drop_semester_2=True)
X_train2, X_test2, y_train2, y_test2 = split_data(X2, y2)

print("--- Without semester 2 ---")
print("Dummy:", score_model(dummy, X_train2, y_train2))
print("Logistic Regression:", score_model(logreg, X_train2, y_train2))
print("Perceptron:", score_model(perceptron, X_train2, y_train2))

# predictions on training data for confusion matrix
logreg_pipe = Pipeline([("prep", make_preprocessor(X_train)), ("model", logreg)])
predictions = cross_val_predict(logreg_pipe, X_train, y_train, cv=CV_FOLDS)
ConfusionMatrixDisplay.from_predictions(y_train, predictions, normalize="true")
plt.title("Confusion Matrix - Logistic Regression Predictions on Training Data")
plt.savefig("figures/baseline_logreg_confusion.png")
plt.show()