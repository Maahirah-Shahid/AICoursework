"""
Cleaning and preprocessing the dataset. 
Loads the dataset and checks for missing values, duplicates, class imbalance and misleading data such as the grades of 0.
It also one-hot encodes the category columns, standardises the numeric columns.
Uses the split 80/20, keeping the same percentage of each class, and all models use this file.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

try:
    PROJECT_FOLDER = Path(__file__).resolve().parent 
    
#__file__ doesn't exist when code is run cell by cell
except NameError: 
    PROJECT_FOLDER = Path.cwd()

DATA_FILE = PROJECT_FOLDER / "data.csv"
FIGURES_FOLDER = PROJECT_FOLDER / "figures"

TARGET = "Target"
TEST_SIZE = 0.2          #80% of students for training, 20% for testing
RANDOM_STATE = 42        #Fixed random seed
CV_FOLDS = 5             #Number of folds for cross-validation
MIN_CATEGORY_COUNT = 20  #Category codes with fewer students than this are grouped into one "infrequent" column for one-hot encoding.

#Loading the dataset
def load_data(path=DATA_FILE):
    """
    Loads the dataset from a CSV file and returns a pandas DataFrame.
    """
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()  #Removes leading/trailing whitespace from column names
    return df

#checking for missing values, duplicates, misleading features and class balance
def check_data(df):
    print("Rows and columns:", df.shape)
    print("Missing values (whole table):", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())


    #Misleading data for semester grade of 0. A semester grade of 0 means that the student passed no units that semester.
    #Checking that every 0 grade matches the 0 approved units for that semester.
    for sem in ["1st", "2nd"]:
        grade = f"Curricular units {sem} sem (grade)"
        approved = f"Curricular units {sem} sem (approved)"
        zero_grade = df[grade] == 0
        print(f"{sem} semester: {zero_grade.sum()} students have a grade of 0, "
            f"and {(zero_grade & (df[approved] > 0)).sum()} of them passed any units")

    print("\nStudents in each class:")
    print(df[TARGET].value_counts())
    print("\nPercentage in each class:")
    print((df[TARGET].value_counts(normalize=True) * 100).round(1))


#This counts the number of students in each class and plots a bar chart to visualize the class balance.
def plot_class_balance(df, filename="class_balance.png"):
    counts = df[TARGET].value_counts() 

    fig = plt.figure(figsize=(6, 4))  
    ax = fig.add_subplot()            

    bars = ax.bar(counts.index, counts.values, color="#257de0", width=0.6)
    ax.bar_label(bars, labels=[f"{n:,} ({n / len(df):.0%})" for n in counts.values], padding=3, color="#191919")
    ax.set_title("Students in each outcome class", loc="left", color="#191919")
    ax.set_ylabel("Number of students", color="#666666")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, counts.max() * 1.15)
    fig.tight_layout()

    #Saving the figure to the folder
    FIGURES_FOLDER.mkdir(exist_ok=True)
    fig.savefig(FIGURES_FOLDER / filename, dpi=200)
    print("Saved chart to", FIGURES_FOLDER / filename)
    plt.close(fig)

#Splitting and preparing the dataset for training and testing

#Columns that have a numerical label/codes that stand for categories, so need to be one-hot encoded.
CATEGORICAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",             
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
] 

#Yes/no columns that are 0's and 1's. 
BINARY_COLS = [ 
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

#Real-valued columns and counts, need to get standardized to have mean 0 and variance 1.
NUMERICAL_COLS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

SEMESTER_2_COLS = [col for col in NUMERICAL_COLS if "2nd sem" in col]

def check_column_groups(df):
    """Makes sure every input column is in exactly one group."""
    grouped = CATEGORICAL_COLS + BINARY_COLS + NUMERICAL_COLS
    not_grouped = set(df.columns) - set(grouped) - {TARGET}
    in_two_groups = len(grouped) - len(set(grouped))
    print("\nColumns missing from the groups:", sorted(not_grouped) or "none")
    print("Columns listed in more than one group:", in_two_groups)

#Getting the input columns (X) and the target column (y) from the DataFrame. 
def get_X_y(df, drop_semester_2=False):
    X = df.drop(columns=TARGET)
    if drop_semester_2:
        X = X.drop(columns=SEMESTER_2_COLS)
    y = df[TARGET]
    return X, y

#Splitting the dataset into training(80%) and testing sets(20%). The split is stratified to maintain class balance in both sets.
def split_data(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

#Building the encoding and scaling pipeline for the input columns
def make_preprocessor(X):
    categorical = [col for col in CATEGORICAL_COLS if col in X.columns]
    binary = [col for col in BINARY_COLS if col in X.columns]
    numeric = [col for col in NUMERICAL_COLS if col in X.columns]

    return ColumnTransformer([
        #one 0/1 column per category. Rare codes are grouped together to not get hundreds of empty columns.
        ("categories", OneHotEncoder(min_frequency=MIN_CATEGORY_COUNT, handle_unknown="infrequent_if_exist", sparse_output=False), categorical),
        
        ("numbers", StandardScaler(), numeric), #mean 0, standard deviation 1.
       
        ("yes_no", "passthrough", binary), #Unchanged.
    ])

#The target labels as numbers, for models that need numbers (e.g. neural networks).
CLASS_TO_NUMBER = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}


def labels_to_numbers(y):
    """Turn 'Dropout'/'Enrolled'/'Graduate' into 0/1/2 (for Keras)."""
    return y.map(CLASS_TO_NUMBER)


#Test run
if __name__ == "__main__":
    df = load_data()
    check_data(df)
    plot_class_balance(df)
    check_column_groups(df)

    X, y = get_X_y(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    preprocessor = make_preprocessor(X_train)
    X_train_ready = preprocessor.fit_transform(X_train)  #learns from training data only
    X_test_ready = preprocessor.transform(X_test)        #applies the same steps to test data

    print("\nTraining set:", X_train.shape, "->", X_train_ready.shape, "after encoding")
    print("Test set:    ", X_test.shape, "->", X_test_ready.shape, "after encoding")
    print("\nClass percentages in the training set:")
    print((y_train.value_counts(normalize=True) * 100).round(1))