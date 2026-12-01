"""OIM 3641 Assignment 2: FastAPI model serving.

Serves the scikit-learn pipeline saved by discovery.py (model.joblib).
Run: uv run fastapi dev main.py
Docs: http://127.0.0.1:8000/docs
"""

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

MODEL_PATH = "model.joblib"

# docs_url is None and /docs is served below with vendored Swagger UI assets
# (static/), so the docs page works with no CDN access.
app = FastAPI(title="Adult Income Prediction API", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Loaded once at startup, not inside the endpoint.
model = joblib.load(MODEL_PATH)

FEATURES = [
    "age",
    "workclass",
    "education",
    "education-num",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
    "native-country",
]


class IncomeFeatures(BaseModel):
    age: int = Field(..., description="Age in years")
    workclass: str = Field(..., description="Employment type, e.g. Private")
    education: str = Field(..., description="Highest education, e.g. Bachelors")
    education_num: int = Field(..., alias="education-num", description="Years of education")
    marital_status: str = Field(..., alias="marital-status", description="Marital status")
    occupation: str = Field(..., description="Occupation, e.g. Exec-managerial")
    relationship: str = Field(..., description="Relationship status, e.g. Husband")
    race: str = Field(..., description="Race")
    sex: str = Field(..., description="Sex")
    capital_gain: int = Field(..., alias="capital-gain", description="Capital gain")
    capital_loss: int = Field(..., alias="capital-loss", description="Capital loss")
    hours_per_week: int = Field(..., alias="hours-per-week", description="Hours worked per week")
    native_country: str = Field(..., alias="native-country", description="Country of origin")

    model_config = {"populate_by_name": True}


@app.get("/")
def root():
    return {"message": "Adult Income Prediction API. POST to /predict."}


@app.get("/docs", include_in_schema=False)
def docs():
    return HTMLResponse(
        """<!DOCTYPE html>
<html>
<head>
  <title>Adult Income Prediction API - Swagger UI</title>
  <link rel="stylesheet" type="text/css" href="/static/swagger-ui.css">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="/static/swagger-ui-bundle.js"></script>
  <script>
    SwaggerUIBundle({url: "/openapi.json", dom_id: "#swagger-ui"});
  </script>
</body>
</html>"""
    )


@app.post("/predict")
def predict(features: IncomeFeatures):
    row = features.model_dump(by_alias=True)
    df = pd.DataFrame([row], columns=FEATURES)
    pred = model.predict(df)[0]
    label = ">50K" if int(pred) == 1 else "<=50K"
    return {"prediction": label}
