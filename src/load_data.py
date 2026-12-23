from sklearn.datasets import fetch_california_housing
import pandas as pd

#Load house price dataset 
housing = fetch_california_housing()
df = pd.DataFrame(
    housing.data,
    columns=housing.feature_names
)

# Add target price column 
df["price"] = housing.target

# Display first 5 rows
print(df.head())

#display datset information
print("\nDataset Shape :")
print(df.shape)

#display row and column count
print("\nColum Names: ")
print(df.columns.tolist())

#step 4 : Exploraatory Data Analysis (EDA)

#checks columns names and data types
print("\nDataset Information: ")
print(df.info())

#shows mean, minimum, maximum, and other statistics
print("\nStatistical Summary: ")
print(df.describe())

#checks for missing values
print("\nMissing Values: ")
print(df.isnull().sum())

#checks for duplicate rows
print("\nDuplicate Rows: ")
print(df.duplicated().sum())

#House price distribution

import matplotlib.pyplot as plt
import seaborn as sns

#Price distribution plot
plt.figure(figsize=(8, 5))

sns.histplot(df["price"], bins=40, kde=True)

plt.title("Distribution of House prices")
plt.xlabel("House Price ($100,000s)")
plt.ylabel("Frequency")

plt.show()

#Median income vs house price

plt.figure(figsize=(8, 5))

sns.scatterplot(
    x=df["MedInc"],
    y=df["price"],
    alpha=0.4
    )

plt.title("Median Income vs House Price")
plt.xlabel("Median Income ")
plt.ylabel("House Price ($100,000s)")

plt.show()

#Correlation heatmap

plt.figure(figsize=(10, 7))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.show()


# Step 5: Data Preprocessing

# Separate input features and target
X = df.drop("price", axis=1)
y = df["price"]

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

#We divide the data into training and testing sets
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)

#Step 6 – Train Your First Machine Learning Model

from sklearn.linear_model import LinearRegression

#Create the model
model = LinearRegression()

#Train the model
model.fit(X_train, y_train)

print("\nModel Training Completed Successsfully!")

#Make Predictions

y_pred = model.predict(X_test)

print("\nFirst 10 Actual Prices:")
print(y_test.head(10).values)

print("\nFirst 10 Predicted Prices:")
print(y_pred[:10])

# Step 7: Model Evaluation

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Results:")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Step 8: Save Trained Model

import joblib

joblib.dump(model, "models/house_price_model.pkl")

print("\nModel Saved Successfully!")