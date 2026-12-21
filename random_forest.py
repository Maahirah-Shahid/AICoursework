import numpy as np
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, validation_curve, GridSearchCV
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from preprocessing import (load_data, get_X_y,split_data, make_preprocessor, RANDOM_STATE,CV_FOLDS, FIGURES_FOLDER)

df = load_data()
X, y = get_X_y(df)
X_train, X_test, y_train, y_test = split_data(X, y)

def make_rf(**params):
    return Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE, **params)),

    ])