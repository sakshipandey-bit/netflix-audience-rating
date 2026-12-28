
import os
import joblib
import pandas as pd

from flask import Flask, render_template, request, jsonify


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "deployment_rf_25.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "netflix_titles.csv"
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
features = bundle["features"]
classes = bundle["classes"]
model_name = bundle["model_name"]

print("Model loaded successfully:", model_name)


# ==========================================
# 3. LOAD NETFLIX DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

df["title_lower"] = (
    df["title"]
    .fillna("")
    .astype(str)
    .str.lower()
)

print("Netflix dataset loaded:", len(df), "records")


# ==========================================
# 4. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        ratings=classes,
        model_name=model_name
    )


# ==========================================
# 5. SEARCH NETFLIX TITLES
# ==========================================

@app.route("/search")
def search_title():

    query = request.args.get("q", "").strip().lower()

    if not query:
        return jsonify([])

    matches = df[
        df["title_lower"].str.contains(
            query,
            regex=False,
            na=False
        )
    ].head(8)

    results = []

    for _, row in matches.iterrows():

        results.append({

            "title": str(row["title"]),

            "type": str(row["type"]),

            "release_year": int(row["release_year"]),

            "country": (
                str(row["country"])
                if pd.notna(row["country"])
                else ""
            ),

            "listed_in": (
                str(row["listed_in"])
                if pd.notna(row["listed_in"])
                else ""
            ),

            "director": (
                str(row["director"])
                if pd.notna(row["director"])
                else ""
            ),

            "duration": (
                str(row["duration"])
                if pd.notna(row["duration"])
                else ""
            ),

            "actual_rating": (
                str(row["rating"])
                if pd.notna(row["rating"])
                else ""
            )

        })

    return jsonify(results)


# ==========================================
# 6. PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Invalid prediction request."
            }), 400

        # ----------------------------------
        # Validate required inputs
        # ----------------------------------

        content_type = str(data.get("type", "")).strip()

        if content_type not in ["Movie", "TV Show"]:
            return jsonify({
                "success": False,
                "error": "Please select Movie or TV Show."
            }), 400

        year_value = data.get("release_year")

        if year_value is None or str(year_value).strip() == "":
            return jsonify({
                "success": False,
                "error": "Please enter a release year."
            }), 400

        try:
            release_year = int(year_value)
        except (ValueError, TypeError):
            return jsonify({
                "success": False,
                "error": "Release year must be a valid number."
            }), 400

        if release_year < 1900 or release_year > 2026:
            return jsonify({
                "success": False,
                "error": "Enter a release year between 1900 and 2026."
            }), 400

        # ----------------------------------
        # Prepare exact model input
        # ----------------------------------

        input_data = {

            "type": content_type,

            "release_year": release_year,

            "country": str(
                data.get("country") or "Unknown"
            ).strip() or "Unknown",

            "listed_in": str(
                data.get("listed_in") or "Unknown"
            ).strip() or "Unknown",

            "director": str(
                data.get("director") or "Unknown"
            ).strip() or "Unknown",

            "duration": str(
                data.get("duration") or "Unknown"
            ).strip() or "Unknown"

        }

        # ----------------------------------
        # Create DataFrame
        # ----------------------------------

        input_df = pd.DataFrame(
            [input_data],
            columns=features
        )

        # ----------------------------------
        # Generate prediction
        # ----------------------------------

        prediction = model.predict(input_df)[0]

        # ----------------------------------
        # Calculate probability scores
        # ----------------------------------

        probabilities = {}

        if hasattr(model, "predict_proba"):

            probability_values = model.predict_proba(
                input_df
            )[0]

            probabilities = {

                str(label): round(
                    float(probability) * 100,
                    2
                )

                for label, probability in zip(
                    model.classes_,
                    probability_values
                )

            }

        # ----------------------------------
        # Return complete response
        # ----------------------------------

        return jsonify({

            "success": True,

            "predicted_rating": str(prediction),

            "probabilities": probabilities,

            "model_name": model_name,

            "input_data": input_data

        })

    except Exception as error:

        app.logger.exception("Prediction error")

        return jsonify({

            "success": False,

            "error": str(error)

        }), 500


# ==========================================
# 7. RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5001
    )
