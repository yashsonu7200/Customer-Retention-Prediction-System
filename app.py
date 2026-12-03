
from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("models/customer_churn_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


# Individual Customer Prediction
@app.route("/predict", methods=["GET", "POST"])
def predict():

    if request.method == "POST":

        customer = {
            "gender": request.form["gender"],
            "SeniorCitizen": int(request.form["SeniorCitizen"]),
            "Partner": request.form["Partner"],
            "Dependents": request.form["Dependents"],
            "tenure": int(request.form["tenure"]),
            "PhoneService": request.form["PhoneService"],
            "MultipleLines": request.form["MultipleLines"],
            "InternetService": request.form["InternetService"],
            "OnlineSecurity": request.form["OnlineSecurity"],
            "OnlineBackup": request.form["OnlineBackup"],
            "DeviceProtection": request.form["DeviceProtection"],
            "TechSupport": request.form["TechSupport"],
            "StreamingTV": request.form["StreamingTV"],
            "StreamingMovies": request.form["StreamingMovies"],
            "Contract": request.form["Contract"],
            "PaperlessBilling": request.form["PaperlessBilling"],
            "PaymentMethod": request.form["PaymentMethod"],
            "MonthlyCharges": float(request.form["MonthlyCharges"]),
            "TotalCharges": float(request.form["TotalCharges"])
        }

        input_data = pd.DataFrame([customer])

        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1] * 100

        if probability >= 70:
            risk = "High"
            recommendation = "Offer a loyalty discount or suitable long-term contract."
        elif probability >= 40:
            risk = "Medium"
            recommendation = "Contact the customer and offer personalized support."
        else:
            risk = "Low"
            recommendation = "Continue regular engagement and customer support."

        return render_template(
            "predict.html",
            prediction="Likely to Leave" if prediction == 1 else "Likely to Stay",
            probability=round(probability, 2),
            risk=risk,
            recommendation=recommendation
        )

    return render_template("predict.html")


# Advanced Customer Dashboard
@app.route("/dashboard")
def dashboard():

    data = pd.read_csv("data/cleaned_data.csv")

    total_customers = len(data)
    churned = int(data["Churn"].sum())
    retained = total_customers - churned

    churn_rate = round((churned / total_customers) * 100, 2)
    retention_rate = round((retained / total_customers) * 100, 2)

    monthly_revenue_at_risk = round(
        data.loc[data["Churn"] == 1, "MonthlyCharges"].sum(), 2
    )

    return render_template(
        "dashboard.html",
        total=total_customers,
        churned=churned,
        retained=retained,
        churn_rate=churn_rate,
        retention_rate=retention_rate,
        monthly_revenue_at_risk=monthly_revenue_at_risk
    )


# Project Documentation
@app.route("/documentation")
def documentation():
    return render_template("documentation.html")


# About Developer
@app.route("/about")
def about():
    return render_template("about.html")


# Bulk Customer Prediction
@app.route("/bulk-predict", methods=["GET", "POST"])
def bulk_predict():

    if request.method == "POST":

        try:
            file = request.files.get("file")

            if not file or file.filename == "":
                return render_template(
                    "bulk_predict.html",
                    error="Please select a CSV file."
                )

            if not file.filename.lower().endswith(".csv"):
                return render_template(
                    "bulk_predict.html",
                    error="Please upload a CSV file only."
                )

            data = pd.read_csv(file)

            required_columns = [
                "gender", "SeniorCitizen", "Partner", "Dependents",
                "tenure", "PhoneService", "MultipleLines",
                "InternetService", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV",
                "StreamingMovies", "Contract", "PaperlessBilling",
                "PaymentMethod", "MonthlyCharges", "TotalCharges"
            ]

            missing = [
                col for col in required_columns
                if col not in data.columns
            ]

            if missing:
                return render_template(
                    "bulk_predict.html",
                    error="Missing columns: " + ", ".join(missing)
                )

            input_data = data[required_columns].copy()

            numeric_columns = [
                "SeniorCitizen", "tenure",
                "MonthlyCharges", "TotalCharges"
            ]

            for col in numeric_columns:
                input_data[col] = pd.to_numeric(
                    input_data[col], errors="coerce"
                )

            if input_data[numeric_columns].isnull().any().any():
                return render_template(
                    "bulk_predict.html",
                    error="Please check numeric values in your CSV file."
                )

            predictions = model.predict(input_data)
            probabilities = model.predict_proba(input_data)[:, 1] * 100

            data["Prediction"] = [
                "Likely to Leave" if p == 1 else "Likely to Stay"
                for p in predictions
            ]

            data["Churn Probability (%)"] = probabilities.round(2)

            data["Risk Level"] = [
                "High" if p >= 70 else
                "Medium" if p >= 40 else "Low"
                for p in probabilities
            ]

            # Save prediction report
            data.to_csv(
                "static/bulk_prediction_report.csv",
                index=False
            )

            result_table = data.to_html(
                index=False,
                classes="table",
                border=0
            )

            return render_template(
                "bulk_predict.html",
                tables=result_table
            )

        except Exception as e:
            return render_template(
                "bulk_predict.html",
                error="Error processing file: " + str(e)
            )

    return render_template("bulk_predict.html")


if __name__ == "__main__":
    app.run(debug=True)
