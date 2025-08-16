import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib
import argparse
import os

def train_and_predict(data_file, target_column, predict_file=None):
    # Load training data
    data = pd.read_csv(data_file)

    # Split features and target
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Select numeric features only
    X = X.select_dtypes(include=[np.number])

    # Handle missing values
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    # Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Create pipeline with scaler + linear regression
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression())
    ])

    # Train model
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    print("Model Performance:")
    print("MSE:", mean_squared_error(y_test, y_pred))
    print("R²:", r2_score(y_test, y_pred))

    # Save model
    joblib.dump(model, "house_price_linear.joblib")
    print("✅ Model saved as house_price_linear.joblib")
    # --- Always create predictions.csv ---
    if predict_file and os.path.exists(predict_file):
        # If test file provided, use it
        test_data = pd.read_csv(predict_file)
        test_features = test_data.select_dtypes(include=[np.number])
        test_features = imputer.transform(test_features)

        test_pred = model.predict(test_features)

        output = pd.DataFrame({
            "Id": test_data.index,
            "PredictedPrice": test_pred
        })
      
    else:
        # Otherwise, use training data for predictions (with Actual vs Predicted)
        train_pred = model.predict(X)
        output = pd.DataFrame({
            "Actual": y,
            "Predicted": train_pred
        })

        print("\nSample Predictions (Actual vs Predicted):")
        print(output.head())

        # --- Plot Actual vs Predicted ---
        plt.figure(figsize=(8, 6))
        plt.scatter(y, train_pred, alpha=0.6, edgecolors="k")
        plt.xlabel("Actual Prices")
        plt.ylabel("Predicted Prices")
        plt.title("Actual vs Predicted House Prices")
        plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")  # 45° reference line
        plt.tight_layout()
        plt.savefig("actual_vs_predicted.png")  # save graph as PNG
        plt.savefig("actual_vs_predicted.png")
        print("📊 Plot saved as actual_vs_predicted.png")
        print("📊 Graph saved as actual_vs_predicted.png")




if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="House Price Prediction with Linear Regression")
    parser.add_argument("--data", required=True, help="Path to training data CSV")
    parser.add_argument("--target", required=True, help="Target column name")
    parser.add_argument("--predict_csv", required=False, help="Optional test dataset CSV")
    args = parser.parse_args()

    train_and_predict(args.data, args.target, args.predict_csv)
