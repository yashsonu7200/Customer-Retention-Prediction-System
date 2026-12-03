
import pandas as pd

# Load dataset
data = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Total customers
print("Total Customers:", len(data))

# Dataset information
print("\nDataset Information:")
print(data.info())

# Missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Customer Churn Count
print("\nCustomer Churn Count:")
print(data["Churn"].value_counts())

# Customer Churn Percentage
print("\nCustomer Churn Percentage:")
print(data["Churn"].value_counts(normalize=True) * 100)


import matplotlib.pyplot as plt
import seaborn as sns

# Count customers who stayed and left
churn_count = data["Churn"].value_counts()

# Create bar graph
plt.figure(figsize=(7, 5))

sns.barplot(
    x=churn_count.index,
    y=churn_count.values
)

plt.title("Customer Churn Distribution")
plt.xlabel("Customer Status")
plt.ylabel("Number of Customers")

plt.savefig("static/churn_distribution.png")

plt.show()

# Analyze churn based on contract type

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="Contract",
    hue="Churn"
)

plt.title("Customer Churn Based on Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")

plt.savefig("static/contract_churn.png")

plt.show()

# Analyze Monthly Charges and Customer Churn

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Churn",
    y="MonthlyCharges",
    hue="Churn"
)

plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")

plt.savefig("static/monthly_charges.png")

plt.show()



# Analyze Customer Tenure and Churn

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Churn",
    y="tenure",
    hue="Churn"
)

plt.title("Customer Tenure vs Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Tenure (Months)")

plt.savefig("static/tenure_churn.png")

plt.show()


# Analyze Customer Churn by Payment Method

plt.figure(figsize=(10, 5))

sns.countplot(
    data=data,
    x="PaymentMethod",
    hue="Churn"
)

plt.title("Customer Churn Based on Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Number of Customers")

plt.xticks(rotation=20)

plt.savefig("static/payment_churn.png")

plt.show()


# Correlation Analysis

# Select numerical columns
numeric_data = data.select_dtypes(include=["number"])

# Calculate correlation
correlation = numeric_data.corr()

# Create heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Customer Data Correlation Heatmap")

plt.savefig("static/correlation_heatmap.png")

plt.show()
