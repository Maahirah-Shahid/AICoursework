import os
import pandas as pd

#read in the file, store in a DataFrame
path = "."
filename_read = os.path.join(path, "data.csv")
print(os.getcwd())

#data is separated by ';', so we need to use sep=';'
df = pd.read_csv("data.csv", sep=";")
df.columns = df.columns.str.strip()

#print the data
print(df)