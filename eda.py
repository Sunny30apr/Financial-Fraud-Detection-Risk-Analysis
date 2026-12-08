import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/transactions.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())

print(df["isFraud"].value_counts())

sns.countplot(data=df, x="isFraud")
plt.title("Fraud vs Non-Fraud Transactions")
plt.show()

sns.countplot(
    data=df,
    x="type",
    hue="isFraud"
)

plt.title("Fraud by Transaction Type")
plt.show()