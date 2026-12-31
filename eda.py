# eda: exploring the student dropout dataset

import pandas as pd
import matplotlib.pyplot as plt
from preprocessing import load_data, NUMERICAL_COLS

df = load_data()
print(df.head())
print(df.shape)
print(df["Target"].value_counts())
print(df.describe())

# chart for tuition fees vs outcome
fees = df.groupby("Tuition fees up to date")["Target"].value_counts(normalize=True).unstack() * 100
print(fees)
fees.plot(kind="bar", rot=0)
plt.xlabel("Tuition fees up to date \n (0 = no, 1 = yes)")
plt.ylabel("Students (%)")
plt.title("Outcome by whether \n tuition fees are paid")
plt.savefig("figures/fees_vs_outcome.png")
plt.show()

# chart for debtor vs outcome
debtor = df.groupby("Debtor")["Target"].value_counts(normalize=True).unstack() * 100
print(debtor)
debtor.plot(kind="bar", rot=0)
plt.xlabel("Debtor \n (0 = no, 1 = yes)")
plt.ylabel("Students (%)")
plt.title("Outcome by whether \n student is a debtor")
plt.savefig("figures/debtor_vs_outcome.png")
plt.show()

# chart for scholarship holders vs outcome
sh = df.groupby("Scholarship holder")["Target"].value_counts(normalize=True).unstack() * 100
print(sh)
sh.plot(kind="bar", rot=0)
plt.xlabel("Scholarship holder \n (0 = no, 1 = yes)")
plt.ylabel("Students (%)")
plt.title("Outcome by whether student \n is a scholarship holder")
plt.savefig("figures/scholarship_holder_vs_outcome.png")
plt.show()

# chart for units passed in 1st semester by outcome
df.boxplot(column="Curricular units 1st sem (approved)", by="Target")
plt.suptitle("")
plt.title("Units passed in 1st semester by outcome")
plt.xlabel("Outcome")
plt.ylabel("Curricular units approved (passed)")
plt.savefig("figures/units_1st_sem_by_outcome.png")
plt.show()

# chart for units passed in 2nd semester by outcome
df.boxplot(column="Curricular units 2nd sem (approved)", by="Target")
plt.suptitle("")
plt.title("Units passed in 2nd semester by outcome")
plt.xlabel("Outcome")
plt.ylabel("Curricular units approved (passed)")
plt.savefig("figures/units_2nd_sem_by_outcome.png")
plt.show()

# correlation heatmap of the numeric features and dropout
# 1 = dropped out, 0 = didn't, so the outcome can be included in the correlations
df["Dropout"] = (df["Target"] == "Dropout").astype(int)
corr = df[NUMERICAL_COLS + ["Dropout"]].corr()
plt.figure(figsize=(10, 8))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("Correlation between numeric features and dropout")
plt.tight_layout()
plt.savefig("figures/correlation_heatmap.png")
plt.show()
print(corr["Dropout"].sort_values())

# correlation of the yes/no columns with dropout
for col in ["Tuition fees up to date", "Debtor", "Scholarship holder"]:
    print(col, round(df[col].corr(df["Dropout"]), 2))

# Findings:
# - Units passed and grades have the strongest link to dropout (about -0.5)
# - Tuition fees being paid is the strongest yes/no link (-0.43) - debtors (+0.23)
#   and scholarship holders (-0.25) have weaker links
# - Older students are more likely to drop out (age +0.25)
# - The results of 1st and 2nd semester have a high correlation (0.90), so they overlap
#   This is why removing semester 2 only costs a little accuracy,
#   and why feature importance gets shared between them
# - Units enrolled matters much less than units passed (about -0.1 vs -0.5)
# - Economic columns (such as GDP, inflation, unemployment) have little relation to dropout