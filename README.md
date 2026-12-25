# AgriSense AI

A Flask-based Introduction to Data Science project. It demonstrates an end-to-end tabular data workflow using Pandas, NumPy, Scikit-learn, SQLite, HTML, CSS, JavaScript, Chart.js and the Open-Meteo API. It uses classical ML models only; no CNN or image-based diagnosis is used.

## Run locally on Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Deploy to Vercel

The Flask app is exposed from the root `app.py` entrypoint. Vercel detects Flask from `requirements.txt`. `vercel.json` includes the templates, static assets and default CSV in the function bundle.

```powershell
vercel link
vercel deploy --prod
```

The upload limit is 4 MB to stay below the Vercel Functions request-body limit.

## Features

- Dataset overview, preview, type and quality inspection, and CSV download.
- CSV upload and model retraining (requires `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, and `label`; `yield_t_ha` is optional).
- Missing-value handling, duplicate removal, outlier filtering, feature scaling and categorical encoding.
- EDA statistics, histograms, box-plot summary, scatter plot, crop-frequency charts and correlation matrix.
- Event and conditional probability plus a Bayes calculator.
- Crop recommendation from Logistic Regression, KNN, Decision Tree and Random Forest candidates.
- Yield estimation from Linear Regression and Random Forest Regressor when a valid `yield_t_ha` field is present.
- Fertilizer nutrient screening, K-Means clustering, model comparison, weather forecast and activity report.

## Storage on Vercel

The deployment bundle is read-only. The app therefore places its mutable CSV snapshot, SQLite history and scaling metadata under `/tmp` on Vercel. This makes the demo endpoints operational, but `/tmp` belongs to one function instance and is not durable or shared between instances. Uploaded datasets and prediction history can reset after an instance restarts or when requests reach another instance. For durable multi-instance data, connect a hosted database and persistent object storage before treating it as production data storage.

Locally, active CSV data and history are kept under `data/`.

## Dataset and limitations

The built-in dataset is synthetic classroom data, not a real Pakistan agricultural survey. Crop probabilities and yield predictions are educational model outputs, not field-validated agronomic advice. Fertilizer screening uses simplified thresholds and does not prescribe application rates. Weather uses the external Open-Meteo service and needs outbound internet access. Uploaded data is not automatically Pakistan-specific. Correlation does not imply causation.
