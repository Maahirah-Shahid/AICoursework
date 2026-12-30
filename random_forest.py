import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_val_predict
from sklearn.model_selection import validation_curve
from sklearn.model_selection import learning_curve
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import f1_score

# Reuse the shared data loading and preprocessing code written by the team
from preprocessing import load_data
from preprocessing import get_X_y
from preprocessing import split_data
from preprocessing import make_preprocessor
from preprocessing import RANDOM_STATE
from preprocessing import CV_FOLDS
from preprocessing import FIGURES_FOLDER
from preprocessing import NUMERICAL_COLS

# this is where scores and the chosen settings are saved (next to the figures folder)
METRICS_FOLDER = FIGURES_FOLDER.parent / "metrics"
BEST_SETTINGS_FILE = METRICS_FOLDER / "rf_best_settings.json"

# The metric used for every comparison in this file
SCORING_METRIC = "f1_macro"

# Forest sizes to try when plotting score against number of trees (Step 3)
TREE_COUNTS_TO_TRY = [1, 5, 10, 25, 50, 100, 200, 400]

#this grid will search every setting 
PARAMETER_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_features": ["sqrt", "log2", 0.3],
    "model__min_samples_leaf": [1, 3, 5],
    "model__class_weight": [None, "balanced"],
    "model__criterion": ["gini", "entropy"],
}

# Different random seeds for the robustness check (Step 6a)
SEEDS_TO_TRY = [0, 1, 2, 3, 4]

# Noise sizes for Step 6b, as a fraction of each numeric column's standard deviation
NOISE_LEVELS = [0.0, 0.05, 0.1, 0.25, 0.5]

# Fractions of the training data kept for Step 6c
TRAINING_FRACTIONS = [0.5, 0.75, 0.9, 1.0]

# Columns compared between correctly and wrongly classified Enrolled students (Step 5)
COLUMNS_TO_COMPARE = [
    "Curricular units 1st sem (approved)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Admission grade",
    "Age at enrollment",
    "Tuition fees up to date",
]

#building a pipeline preprocessing to random forest
def make_random_forest(train_features, random_state=RANDOM_STATE, **forest_settings):
    preprocessor = make_preprocessor(train_features)
    forest = RandomForestClassifier(
        random_state=random_state,
        **forest_settings,
    )
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("model", forest),
    ])
    return pipeline

#returns the macro f1 score for each cross validated fold for a forest
def cross_validated_score(train_features, train_labels, cv=CV_FOLDS, random_state=RANDOM_STATE, **forest_settings):
    #a new pipeline with requested settings
    pipeline = make_random_forest(
        train_features,
        random_state=random_state,
        **forest_settings,
    )
    fold_scores = cross_val_score(
        pipeline,
        train_features,
        train_labels,
        cv=cv,
        scoring=SCORING_METRIC,
        n_jobs=-1,
    )
    return fold_scores

#prints a result and stores it so that all the cores can be saved at the end
def log_result(results_log, experiment, fold_scores):
    """Print a score and remember it so it can be saved to a CSV at the end."""
    mean_score = fold_scores.mean()
    score_spread = fold_scores.std()
    print(f"{experiment}: {mean_score:.3f} (SD {score_spread:.3f})")
    results_log.append({
        "experiment": experiment,
        "macro_f1_mean": round(mean_score, 4),
        "macro_f1_sd": round(score_spread, 4),
    })

#saves figures that are created into the figures folder
def save_figure(figure, filename):
    
    FIGURES_FOLDER.mkdir(exist_ok=True)
    figure.savefig(FIGURES_FOLDER / filename, dpi=200)
    plt.close(figure)
    print(f"Saved figures/{filename}")

#step 1. here the scores of a plain 100 tree forest with the default settings are used as the baseline
def step_1_baseline(train_features, train_labels, results_log):
    """Step 1: a plain random forest with 100 trees and default settings."""
    print("\n--- Step 1: baseline ---")

    fold_scores = cross_validated_score(
        train_features,
        train_labels,
        n_estimators=100,
    )

    log_result(results_log, "Baseline RF (100 trees, default)", fold_scores)

#step 2. here, the comparison is between the defualt class weights and balanced class weights
def step_2_class_weights(train_features, train_labels, results_log):
    """Step 2: compare default weighting with 'balanced' class weights."""
    print("\n--- Step 2: class weights ---")

    # "balanced" makes mistakes on small classes (Enrolled) cost more
    for class_weight in [None, "balanced"]:
        fold_scores = cross_validated_score(
            train_features,
            train_labels,
            n_estimators=100,
            class_weight=class_weight,
        )

        log_result(results_log, f"RF 100 trees, class_weight={class_weight}", fold_scores)


#step 3. plots trainig and validation scores against the number of trees
def step_3_number_of_trees(train_features, train_labels):
   
    print("\n--- Step 3: number of trees ---")

    pipeline = make_random_forest(train_features, class_weight="balanced")

    curve_result = validation_curve(
        pipeline,
        train_features,
        train_labels,
        param_name="model__n_estimators",
        param_range=TREE_COUNTS_TO_TRY,
        cv=CV_FOLDS,
        scoring=SCORING_METRIC,
        n_jobs=-1,
    )

    # validation_curve returns (training scores, validation scores)
    training_scores = curve_result[0]
    validation_scores = curve_result[1]

    # Average over the folds, giving one number per forest size
    mean_training_scores = training_scores.mean(axis=1)
    mean_validation_scores = validation_scores.mean(axis=1)

    for tree_count, score in zip(TREE_COUNTS_TO_TRY, mean_validation_scores):
        print(f"{tree_count} trees: validation macro-F1 = {score:.3f}")

    figure = plt.figure(figsize=(7, 4.5))
    axes = figure.add_subplot()

    axes.plot(TREE_COUNTS_TO_TRY, mean_training_scores, marker="o", label="Training")
    axes.plot(TREE_COUNTS_TO_TRY, mean_validation_scores, marker="o", label="Validation")

    axes.set_xscale("log")
    axes.set_xlabel("Number of trees (n_estimators)")
    axes.set_ylabel("Macro-F1")
    axes.set_title("Random forest: score against number of trees")
    axes.legend()
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    save_figure(figure, "rf_trees_curve.png")

#step 4. tries every combination in the PARAMETER_GRID with cross validation on the training data and returns the search
def step_4_grid_search(train_features, train_labels, results_log):
    
    print("\n--- Step 4: grid search (this can take several minutes) ---")

    pipeline = make_random_forest(train_features)

    search = GridSearchCV(
        pipeline,
        PARAMETER_GRID,
        cv=CV_FOLDS,
        scoring=SCORING_METRIC,
        n_jobs=-1,
    )

    # Only the training data is used here; the test set stays untouched
    search.fit(train_features, train_labels)

    print("Best settings:", search.best_params_)
    print(f"Best cross-validated macro-F1: {search.best_score_:.3f}")

    results_log.append({
        "experiment": "Tuned RF (grid search best, 5-fold CV)",
        "macro_f1_mean": round(search.best_score_, 4),
        "macro_f1_sd": round(search.cv_results_["std_test_score"][search.best_index_], 4),
    })

    return search

#turns the grid search's best settings into plain forest settings
def get_forest_settings(search):
    forest_settings = {}
    for name, value in search.best_params_.items():
        plain_name = name.replace("model__", "")
        forest_settings[plain_name] = value
    return forest_settings

#saves the best settingsto a json file so that they can be reloaded
def save_best_settings(forest_settings):
    METRICS_FOLDER.mkdir(exist_ok=True)
    with open(BEST_SETTINGS_FILE, "w") as settings_file:
        json.dump(forest_settings, settings_file, indent=2)
    print(f"Saved {BEST_SETTINGS_FILE.name}")

#plots the best cv score 
def plot_hyperparameter_effects(search):
    results_table = pd.DataFrame(search.cv_results_)
    settings_to_plot = list(PARAMETER_GRID.keys())
    figure, all_axes = plt.subplots(
        1,
        len(settings_to_plot),
        figsize=(16, 4),
        sharey=True,
    )
    for axes, setting in zip(all_axes, settings_to_plot):
        column_name = "param_" + setting

        # The default class_weight (None) comes back as a missing value, which
        # groupby would silently drop, so give it a readable label first
        raw_values = results_table[column_name]
        value_labels = raw_values.where(raw_values.notna(), "None").astype(str)

        best_score_per_value = results_table.groupby(value_labels, sort=False)["mean_test_score"].max()

        axes.bar(best_score_per_value.index, best_score_per_value.values)
        axes.set_xlabel(setting.replace("model__", ""))
        axes.tick_params(axis="x", rotation=30)
        axes.grid(True, axis="y", alpha=0.3)

    all_axes[0].set_ylabel("Best cross-validated macro-F1")

    # Zoom in on the range the scores actually fall in
    lowest_score = results_table["mean_test_score"].min()
    highest_score = results_table["mean_test_score"].max()
    all_axes[0].set_ylim(lowest_score - 0.02, highest_score + 0.01)

    figure.suptitle("Random forest: effect of each setting")
    figure.tight_layout()

    save_figure(figure, "rf_hyperparameter_effects.png")



#step 5. confusion matrix and enrolled error comparison
def step_5_error_analysis(train_features, train_labels, forest_settings):
    
    print("\n--- Step 5: error analysis (cross-validated predictions) ---")
    pipeline = make_random_forest(train_features, **forest_settings)
    cv_predictions = cross_val_predict(
        pipeline,
        train_features,
        train_labels,
        cv=CV_FOLDS,
        n_jobs=-1,
    )

    true_labels = train_labels.to_numpy()
    class_names = sorted(set(true_labels))

    # Precision, recall and F1 for each class
    print(classification_report(true_labels, cv_predictions))

    # Confusion matrix: rows are the true class, columns are the predicted class
    ConfusionMatrixDisplay.from_predictions(
        true_labels,
        cv_predictions,
        labels=class_names,
    )
    plt.title("Random forest: confusion matrix (cross-validated, training data)")
    plt.tight_layout()
    save_figure(plt.gcf(), "rf_confusion_matrix.png")

    # Which Enrolled students are being missed, and where do they go?
    is_enrolled = true_labels == "Enrolled"
    enrolled_correct = is_enrolled & (cv_predictions == "Enrolled")
    enrolled_wrong = is_enrolled & (cv_predictions != "Enrolled")

    print("Enrolled students misclassified as:")
    print(pd.Series(cv_predictions[enrolled_wrong]).value_counts().to_string())

    # Compare average feature values of the groups
    comparison_table = pd.DataFrame({
        "Enrolled, predicted correctly": train_features.loc[enrolled_correct, COLUMNS_TO_COMPARE].mean(),
        "Enrolled, misclassified": train_features.loc[enrolled_wrong, COLUMNS_TO_COMPARE].mean(),
        "All Dropout": train_features.loc[true_labels == "Dropout", COLUMNS_TO_COMPARE].mean(),
        "All Graduate": train_features.loc[true_labels == "Graduate", COLUMNS_TO_COMPARE].mean(),
    })

    print("\nAverage values by group:")
    print(comparison_table.round(2).to_string())

    METRICS_FOLDER.mkdir(exist_ok=True)
    comparison_table.round(3).to_csv(METRICS_FOLDER / "rf_enrolled_error_comparison.csv")


#step 6. repeats cross validation with different seeds to check the results is stable

def step_6a_seeds(train_features, train_labels, forest_settings, results_log):

    print("\n--- Step 6a: robustness across random seeds ---")

    seed_means = []

    for seed in SEEDS_TO_TRY:
        #shuffled fold, is different for each seed
        shuffled_folds = StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=seed,
        )

        fold_scores = cross_validated_score(
            train_features,
            train_labels,
            cv=shuffled_folds,
            random_state=seed,
            **forest_settings,
        )

        seed_means.append(fold_scores.mean())
        print(f"Seed {seed}: macro-F1 = {fold_scores.mean():.3f}")

    seed_scores = np.array(seed_means)
    log_result(results_log, f"Tuned RF across {len(SEEDS_TO_TRY)} seeds", seed_scores)

#returns a copy of the features with noise added to the numeric columns
def add_noise_to_numeric_columns(features, noise_level, seed):
   
    noisy_features = features.copy()
    random_generator = np.random.default_rng(seed)

    for column in NUMERICAL_COLS:
        column_spread = features[column].std()

        noise = random_generator.normal(
            loc=0.0,
            scale=noise_level * column_spread,
            size=len(features),
        )

        noisy_features[column] = features[column] + noise

    return noisy_features

#adds noise to the numeric inputs and plots hiw the score changes
def step_6b_noise(train_features, train_labels, forest_settings, results_log):
    
    print("\n--- Step 6b: robustness to added noise ---")

    mean_scores = []

    for noise_level in NOISE_LEVELS:
        noisy_features = add_noise_to_numeric_columns(
            train_features,
            noise_level,
            seed=RANDOM_STATE,
        )

        fold_scores = cross_validated_score(
            noisy_features,
            train_labels,
            **forest_settings,
        )

        mean_scores.append(fold_scores.mean())
        log_result(results_log, f"Tuned RF, noise = {noise_level} x SD", fold_scores)

    figure = plt.figure(figsize=(6, 4))
    axes = figure.add_subplot()

    axes.plot(NOISE_LEVELS, mean_scores, marker="o")
    axes.set_xlabel("Noise added (fraction of each column's standard deviation)")
    axes.set_ylabel("Cross-validated macro-F1")
    axes.set_title("Random forest: effect of added noise")
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    save_figure(figure, "rf_noise_robustness.png")

#trainds on only part of the training data nad plots how the score chnage
def step_6c_less_data(train_features, train_labels, forest_settings, results_log):

    print("\n--- Step 6c: robustness to leaving out data ---")

    pipeline = make_random_forest(train_features, **forest_settings)

    curve_result = learning_curve(
        pipeline,
        train_features,
        train_labels,
        train_sizes=TRAINING_FRACTIONS,
        cv=CV_FOLDS,
        scoring=SCORING_METRIC,
        n_jobs=-1,
    )

    # learning_curve returns (sizes used, training scores, validation scores)
    sizes_used = curve_result[0]
    training_scores = curve_result[1]
    validation_scores = curve_result[2]

    mean_training_scores = training_scores.mean(axis=1)
    mean_validation_scores = validation_scores.mean(axis=1)

    for fraction, validation_fold_scores in zip(TRAINING_FRACTIONS, validation_scores):
        log_result(results_log, f"Tuned RF, {int(fraction * 100)}% of training data", validation_fold_scores)

    figure = plt.figure(figsize=(6.5, 4.5))
    axes = figure.add_subplot()

    axes.plot(sizes_used, mean_training_scores, marker="o", label="Training")
    axes.plot(sizes_used, mean_validation_scores, marker="o", label="Validation")
    axes.set_xlabel("Number of training students")
    axes.set_ylabel("Macro-F1")
    axes.set_title("Random forest: effect of training set size")
    axes.legend()
    axes.grid(True, alpha=0.3)
    figure.tight_layout()

    save_figure(figure, "rf_learning_curve.png")


#step 7. plots the forest built in feature 
def step_7a_feature_importance(best_model):
    
    print("\n--- Step 7a: feature importance (built into the forest) ---")

    forest = best_model.named_steps["model"]
    preprocessor = best_model.named_steps["prep"]

    feature_names = preprocessor.get_feature_names_out()
    importances = forest.feature_importances_

    # Positions of the 15 largest importances, largest first
    top_positions = np.argsort(importances)[::-1][:15]

    for position in top_positions:
        print(f"{feature_names[position]}: {importances[position]:.3f}")

    # Reverse the order so the biggest bar appears at the top of the chart
    top_names = feature_names[top_positions][::-1]
    top_values = importances[top_positions][::-1]

    figure = plt.figure(figsize=(8, 6))
    axes = figure.add_subplot()

    axes.barh(top_names, top_values)
    axes.set_xlabel("Importance")
    axes.set_title("Random forest: top 15 features")
    figure.tight_layout()

    save_figure(figure, "rf_feature_importance.png")

#shuffles each column
def step_7b_permutation_importance(train_features, train_labels, forest_settings):
   
    print("\n--- Step 7b: permutation importance (held-out part of training data) ---")

    split_pieces = train_test_split(
        train_features,
        train_labels,
        test_size=0.2,
        stratify=train_labels,
        random_state=RANDOM_STATE,
    )

    sub_train_features = split_pieces[0]
    validation_features = split_pieces[1]
    sub_train_labels = split_pieces[2]
    validation_labels = split_pieces[3]

    pipeline = make_random_forest(sub_train_features, **forest_settings)
    pipeline.fit(sub_train_features, sub_train_labels)

    importance_result = permutation_importance(
        pipeline,
        validation_features,
        validation_labels,
        scoring=SCORING_METRIC,
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    column_names = np.array(validation_features.columns)
    mean_drops = importance_result.importances_mean
    drop_spreads = importance_result.importances_std

    top_positions = np.argsort(mean_drops)[::-1][:15]

    for position in top_positions:
        print(f"{column_names[position]}: drop of {mean_drops[position]:.3f} (SD {drop_spreads[position]:.3f})")

    figure = plt.figure(figsize=(8, 6))
    axes = figure.add_subplot()

    axes.barh(
        column_names[top_positions][::-1],
        mean_drops[top_positions][::-1],
        xerr=drop_spreads[top_positions][::-1],
    )
    axes.set_xlabel("Drop in macro-F1 when the column is shuffled")
    axes.set_title("Random forest: top 15 features by permutation importance")
    figure.tight_layout()

    save_figure(figure, "rf_permutation_importance.png")

#compares all columns against first semester only data
def step_7c_first_semester_only(dataframe, forest_settings, results_log):
   
    print("\n--- Step 7c: all data vs first semester only ---")

    for drop_semester_2 in [False, True]:
        features_and_labels = get_X_y(dataframe, drop_semester_2=drop_semester_2)
        all_features = features_and_labels[0]
        all_labels = features_and_labels[1]

        split_result = split_data(all_features, all_labels)
        train_features = split_result[0]
        train_labels = split_result[2]

        fold_scores = cross_validated_score(
            train_features,
            train_labels,
            **forest_settings,
        )

        log_result(results_log, f"Tuned RF, drop 2nd semester columns = {drop_semester_2}", fold_scores)



#loads the data  make the shared stratified 80/20 split
def load_split_data():
    
    dataframe = load_data()

    features_and_labels = get_X_y(dataframe)
    features = features_and_labels[0]
    labels = features_and_labels[1]

    # train_test_split returns four pieces in this order
    split_result = split_data(features, labels)
    train_features = split_result[0]
    test_features = split_result[1]
    train_labels = split_result[2]
    test_labels = split_result[3]

    return dataframe, train_features, test_features, train_labels, test_labels


def main():
    
    dataframe, train_features, test_features, train_labels, test_labels = load_split_data()

    # test_features and test_labels are deliberately unused in this run
    results_log = []

    step_1_baseline(train_features, train_labels, results_log)
    step_2_class_weights(train_features, train_labels, results_log)
    step_3_number_of_trees(train_features, train_labels)

    search = step_4_grid_search(train_features, train_labels, results_log)
    forest_settings = get_forest_settings(search)
    save_best_settings(forest_settings)
    plot_hyperparameter_effects(search)

    step_5_error_analysis(train_features, train_labels, forest_settings)

    step_6a_seeds(train_features, train_labels, forest_settings, results_log)
    step_6b_noise(train_features, train_labels, forest_settings, results_log)
    step_6c_less_data(train_features, train_labels, forest_settings, results_log)

    step_7a_feature_importance(search.best_estimator_)
    step_7b_permutation_importance(train_features, train_labels, forest_settings)
    step_7c_first_semester_only(dataframe, forest_settings, results_log)

    # Save every score for the report tables
    METRICS_FOLDER.mkdir(exist_ok=True)
    pd.DataFrame(results_log).to_csv(METRICS_FOLDER / "rf_cv_results.csv", index=False)
    print("\nSaved metrics/rf_cv_results.csv")

#scores the frozen settings on the test set
def final_test_evaluation():
   
    print("\n--- FINAL TEST EVALUATION (run once only) ---")

    dataframe, train_features, test_features, train_labels, test_labels = load_split_data()

    with open(BEST_SETTINGS_FILE) as settings_file:
        forest_settings = json.load(settings_file)

    print("Using settings:", forest_settings)

    # Fit on all the training data, then predict the unseen test students
    pipeline = make_random_forest(train_features, **forest_settings)
    pipeline.fit(train_features, train_labels)
    test_predictions = pipeline.predict(test_features)

    print(classification_report(test_labels, test_predictions))

    test_macro_f1 = f1_score(test_labels, test_predictions, average="macro")
    print(f"Test macro-F1: {test_macro_f1:.3f}")

    ConfusionMatrixDisplay.from_predictions(test_labels, test_predictions)
    plt.title("Random forest: confusion matrix (test set)")
    plt.tight_layout()
    save_figure(plt.gcf(), "rf_confusion_matrix_test.png")

    METRICS_FOLDER.mkdir(exist_ok=True)
    pd.DataFrame([{"experiment": "Tuned RF, test set", "macro_f1": round(test_macro_f1, 4)}]).to_csv(
        METRICS_FOLDER / "rf_test_result.csv",
        index=False,
    )


# This guard is needed on Windows because n_jobs=-1 starts extra processes
if __name__ == "__main__":
    if "--final-test" in sys.argv:
        final_test_evaluation()
    else:
        main()