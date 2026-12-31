# eda: exploring the student dropout dataset

import pandas as pd
import matplotlib.pyplot as plt
from preprocessing import load_data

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