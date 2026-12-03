
import pandas as pd

# Load dataset
data = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Remove unnecessary customer ID column
data.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric values
data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

# Remove rows with missing values
data.dropna(inplace=True)

# Convert Churn into numerical values
data["Churn"] = data["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Save cleaned dataset
data.to_csv("data/cleaned_data.csv", index=False)

print("Data preprocessing completed successfully!")
print("Cleaned Dataset Shape:", data.shape)
print("\nMissing Values:")
print(data.isnull().sum().sum())
print("\nData is ready for Machine Learning!")
