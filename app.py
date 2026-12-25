"""AgriSense AI - Flask data science project using classical tabular ML (no CNN)."""
from pathlib import Path
from datetime import datetime
import io
import json
import math
import os
import sqlite3
import tempfile
import threading

import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import HTTPException
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.cluster import KMeans

BASE = Path(__file__).resolve().parent
BUNDLED_DATA = BASE / "data"
IS_VERCEL = os.environ.get("VERCEL", "").lower() in {"1", "true"}
# Vercel's deployment bundle is read-only. All mutable files are placed in /tmp there.
DATA = Path(tempfile.gettempdir()) / "agrisense-ai" if IS_VERCEL else BUNDLED_DATA
DATA.mkdir(parents=True, exist_ok=True)
CSV = DATA / "agrisense_synthetic.csv"
DEFAULT_CSV = BUNDLED_DATA / "agrisense_synthetic.csv"
DB = DATA / "history.sqlite3"
SCALE_FILE = DATA / "feature_scaling.json"
STATE_LOCK = threading.RLock()

app = Flask(__name__)
# Vercel Functions default request-body limit is 4.5 MB; keep multipart uploads below it.
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET = "label"
YIELD = "yield_t_ha"
LIMITS = {
    "N": (0, 300), "P": (0, 300), "K": (0, 300),
    "temperature": (-5, 60), "humidity": (0, 100),
    "ph": (0, 14), "rainfall": (0, 1000),
}
STORAGE_NOTE = (
    "Vercel demo mode: active dataset and history use per-instance temporary storage. "
    "They can reset when an instance restarts or traffic scales to another instance. "
    "A hosted database is required for permanent, cross-instance persistence."
    if IS_VERCEL else
    "Local mode: active dataset and prediction history are saved on this computer."
)

df = pd.DataFrame()
crop_model = None
yield_model = None
crop_classes = []
model_metrics = {}
yield_metrics = {}
model_note = "Synthetic demonstration data"
feature_scaling = None
dataset_source = "synthetic"


def generate_dataset(n=900, seed=42):
    """Create repeatable synthetic classroom data with intentional quality issues."""
    rng = np.random.default_rng(seed)
    crops = np.array([
        "rice", "maize", "chickpea", "kidneybeans", "cotton", "jute",
        "coffee", "wheat", "mungbean", "banana", "mango", "grapes",
    ])
    centers = {
        "rice": [85, 45, 40, 26, 82, 6.2, 210], "maize": [75, 48, 42, 24, 65, 6.5, 85],
        "chickpea": [40, 65, 78, 20, 18, 7.1, 65], "kidneybeans": [20, 68, 20, 20, 22, 5.8, 105],
        "cotton": [115, 46, 20, 27, 55, 6.8, 75], "jute": [80, 45, 40, 25, 80, 6.4, 175],
        "coffee": [100, 25, 30, 23, 60, 6.0, 150], "wheat": [65, 42, 35, 18, 45, 6.8, 65],
        "mungbean": [25, 60, 20, 28, 55, 6.7, 55], "banana": [100, 80, 50, 27, 78, 6.2, 105],
        "mango": [20, 25, 30, 30, 50, 5.8, 95], "grapes": [25, 125, 200, 24, 55, 6.4, 70],
    }
    base_yield = {
        "rice": 4.2, "maize": 5.1, "chickpea": 1.4, "kidneybeans": 1.8,
        "cotton": 2.6, "jute": 2.8, "coffee": 1.2, "wheat": 3.4,
        "mungbean": 1.1, "banana": 28, "mango": 8, "grapes": 12,
    }
    rows = []
    for _ in range(n):
        crop = str(rng.choice(crops))
        values = np.array(centers[crop], dtype=float) + rng.normal(0, [12, 12, 12, 3, 10, .45, 30])
        values = np.maximum(values, [0, 0, 0, 5, 5, 3, 0])
        N, P, K, temp, humidity, ph, rainfall = values
        yield_value = max(.4, base_yield[crop] + .012 * N + .008 * rainfall + rng.normal(0, .65))
        rows.append([
            round(N, 2), round(P, 2), round(K, 2), round(temp, 2),
            round(humidity, 2), round(ph, 2), round(rainfall, 2), crop,
            round(yield_value, 2), str(rng.choice(["Punjab", "Sindh", "KPK", "Balochistan"])),
            int(rng.integers(1, 5)), str(rng.choice(["Rabi", "Kharif"])),
        ])
    out = pd.DataFrame(rows, columns=FEATURES + [TARGET, YIELD, "district", "area_ha", "season"])
    for col in ["N", "P", "humidity", "ph"]:
        out.loc[rng.choice(out.index, size=18, replace=False), col] = np.nan
    out = pd.concat([out, out.sample(12, random_state=seed)], ignore_index=True)
    out.loc[0, "rainfall"] = 950
    out.loc[1, "N"] = 450
    return out


def persist_dataset(frame=None):
    """Persist the active dataset locally or to the function's temporary directory."""
    target = frame if frame is not None else df
    with STATE_LOCK:
        target.to_csv(CSV, index=False)


def db_connect():
    return sqlite3.connect(str(DB), timeout=15)


def db_init():
    DATA.mkdir(parents=True, exist_ok=True)
    with db_connect() as con:
        con.execute(
            "CREATE TABLE IF NOT EXISTS history ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, task TEXT, "
            "input_json TEXT, result_json TEXT)"
        )


def save_history(task, inp, result):
    with db_connect() as con:
        con.execute(
            "INSERT INTO history(created_at, task, input_json, result_json) VALUES(?,?,?,?)",
            (datetime.now().astimezone().isoformat(timespec="seconds"), task,
             json.dumps(inp, ensure_ascii=False), json.dumps(result, ensure_ascii=False)),
        )


def train_models(frame, uploaded=False):
    global crop_model, yield_model, crop_classes, model_metrics, yield_metrics, model_note, dataset_source
    crop_model = None
    yield_model = None
    crop_classes = []
    model_metrics = {}
    yield_metrics = {}

    if all(col in frame.columns for col in FEATURES + [TARGET]):
        valid = frame.dropna(subset=FEATURES + [TARGET]).copy()
        if len(valid) >= 30 and valid[TARGET].nunique() >= 2:
            X = valid[FEATURES].apply(pd.to_numeric, errors="coerce")
            y = valid[TARGET].astype(str)
            try:
                test_count = max(1, math.ceil(.22 * len(valid)))
                can_stratify = y.value_counts().min() >= 2 and test_count >= y.nunique() and (len(valid) - test_count) >= y.nunique()
                Xtr, Xte, ytr, yte = train_test_split(
                    X, y, test_size=.22, random_state=42,
                    stratify=y if can_stratify else None,
                )
            except ValueError:
                Xtr, Xte, ytr, yte = X, X, y, y
            prep = Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ])
            candidates = {
                "Logistic Regression": LogisticRegression(max_iter=1500),
                "KNN": KNeighborsClassifier(n_neighbors=min(5, max(1, len(Xtr) - 1))),
                "Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=42),
                "Random Forest": RandomForestClassifier(n_estimators=120, random_state=42, n_jobs=1),
            }
            best = None
            best_score = -1.0
            for name, estimator in candidates.items():
                try:
                    pipe = Pipeline([("prep", prep), ("model", estimator)])
                    pipe.fit(Xtr, ytr)
                    pred = pipe.predict(Xte)
                    score = accuracy_score(yte, pred)
                    # Avoid presenting in-sample metrics when a tiny dataset forced a fallback split.
                    if not Xte.index.equals(Xtr.index):
                        model_metrics[name] = {
                            "accuracy": round(float(score), 4),
                            "precision": round(float(precision_score(yte, pred, average="weighted", zero_division=0)), 4),
                            "recall": round(float(recall_score(yte, pred, average="weighted", zero_division=0)), 4),
                            "f1": round(float(f1_score(yte, pred, average="weighted", zero_division=0)), 4),
                            "matrix": confusion_matrix(yte, pred, labels=sorted(y.unique())).tolist(),
                            "labels": sorted(y.unique()),
                        }
                    if score > best_score:
                        best_score = score
                        best = pipe
                except Exception as exc:
                    app.logger.warning("Classifier %s failed: %s", name, exc)
            if best is not None:
                crop_model = best
                crop_classes = sorted(y.unique())

    if all(col in frame.columns for col in FEATURES + [YIELD]):
        vy = frame[FEATURES + [YIELD]].copy()
        for col in FEATURES + [YIELD]:
            vy[col] = pd.to_numeric(vy[col], errors="coerce")
        vy = vy.dropna(subset=FEATURES + [YIELD])
        if len(vy) >= 30:
            X = vy[FEATURES]
            y = vy[YIELD]
            try:
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.22, random_state=42)
            except ValueError:
                Xtr, Xte, ytr, yte = X, X, y, y
            reg_candidates = {
                "Linear Regression": LinearRegression(),
                "Random Forest Regressor": RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=1),
            }
            reg_results = {}
            best_reg = None
            best_rmse = float("inf")
            for reg_name, reg_est in reg_candidates.items():
                try:
                    reg_pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", reg_est)])
                    reg_pipe.fit(Xtr, ytr)
                    reg_pred = reg_pipe.predict(Xte)
                    reg_rmse = math.sqrt(mean_squared_error(yte, reg_pred))
                    if len(yte) > 1 and not Xte.index.equals(Xtr.index):
                        reg_results[reg_name] = {
                            "mae": round(float(mean_absolute_error(yte, reg_pred)), 3),
                            "rmse": round(float(reg_rmse), 3),
                            "r2": round(float(r2_score(yte, reg_pred)), 3),
                            "actual": np.round(yte.iloc[:60].values, 2).tolist(),
                            "predicted": np.round(reg_pred[:60], 2).tolist(),
                        }
                    if reg_rmse < best_rmse:
                        best_rmse = reg_rmse
                        best_reg = reg_pipe
                except Exception as exc:
                    app.logger.warning("Regressor %s failed: %s", reg_name, exc)
            yield_model = best_reg
            if reg_results:
                selected = min(reg_results, key=lambda key: reg_results[key]["rmse"])
                yield_metrics = {**reg_results[selected], "selected": selected, "models": reg_results}

    if uploaded:
        dataset_source = "uploaded"
    model_note = ("Models trained from uploaded CSV" if dataset_source == "uploaded" else
                  "Synthetic demonstration data; models trained from the active dataset")


def prediction_frame(values):
    frame = pd.DataFrame([values], columns=FEATURES)
    if feature_scaling:
        for col, params in feature_scaling.items():
            if col in frame.columns and params.get("std"):
                frame[col] = (frame[col] - params["mean"]) / params["std"]
    return frame


def initialize():
    global df, feature_scaling, model_note
    DATA.mkdir(parents=True, exist_ok=True)
    db_init()
    if SCALE_FILE.exists():
        try:
            feature_scaling = json.loads(SCALE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            feature_scaling = None
    global dataset_source
    if CSV.exists():
        df = pd.read_csv(CSV)
        dataset_source = "uploaded" if (DATA / "dataset_source.txt").exists() and (DATA / "dataset_source.txt").read_text(encoding="utf-8").strip() == "uploaded" else "synthetic"
    elif DEFAULT_CSV.exists():
        df = pd.read_csv(DEFAULT_CSV)
        dataset_source = "synthetic"
        persist_dataset(df)
    else:
        df = generate_dataset()
        dataset_source = "synthetic"
        persist_dataset(df)
    train_models(df)


@app.route("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(
        status="ok", rows=int(len(df)), crop_model_ready=crop_model is not None,
        yield_model_ready=yield_model is not None,
        storage_mode="temporary-per-instance" if IS_VERCEL else "local-disk",
        storage_note=STORAGE_NOTE,
    )


@app.get("/api/overview")
def overview():
    return jsonify({
        "rows": int(len(df)), "columns": int(len(df.columns)),
        "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
        "synthetic": model_note.startswith("Synthetic"), "note": model_note,
        "crop_count": int(df[TARGET].nunique()) if TARGET in df else 0,
        "columns_list": list(df.columns), "storage_note": STORAGE_NOTE,
    })


@app.get("/api/data")
def data_info():
    preview_frame = df.head(100).astype(object).where(pd.notna(df.head(100)), None)
    sample = preview_frame.to_dict(orient="records")
    return jsonify({
        "columns": list(df.columns), "types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing": {col: int(value) for col, value in df.isna().sum().items()},
        "duplicates": int(df.duplicated().sum()), "rows": int(len(df)), "preview": sample,
    })


@app.get("/api/download")
def download():
    buffer = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="agrisense_dataset.csv", mimetype="text/csv")


@app.post("/api/upload")
def upload():
    global df, feature_scaling
    uploaded_file = request.files.get("file")
    filename = (uploaded_file.filename or "").lower() if uploaded_file else ""
    if not uploaded_file or not filename.endswith(".csv"):
        return jsonify(error="Please choose a CSV file."), 400
    try:
        incoming = pd.read_csv(uploaded_file)
    except Exception as exc:
        return jsonify(error=f"Could not read CSV: {exc}"), 400
    if len(incoming) < 30:
        return jsonify(error="Upload a dataset with at least 30 data rows so the model can be evaluated."), 400
    missing = [col for col in FEATURES if col not in incoming.columns]
    if missing:
        return jsonify(error="CSV is missing required soil/weather columns: " + ", ".join(missing) + ". Required: " + ", ".join(FEATURES)), 400
    for col in FEATURES:
        incoming[col] = pd.to_numeric(incoming[col], errors="coerce")
    if TARGET not in incoming:
        return jsonify(error=f'CSV must also contain a "{TARGET}" column to train crop recommendation. Your dataset was not loaded.'), 400
    incoming[TARGET] = incoming[TARGET].astype("string").str.strip()
    incoming[TARGET] = incoming[TARGET].replace("", pd.NA)
    if incoming[TARGET].nunique(dropna=True) < 2:
        return jsonify(error="The label column needs at least two crop classes."), 400
    with STATE_LOCK:
        df = incoming.reset_index(drop=True)
        feature_scaling = None
        if SCALE_FILE.exists():
            SCALE_FILE.unlink(missing_ok=True)
        (DATA / "dataset_source.txt").write_text("uploaded", encoding="utf-8")
        persist_dataset(df)
        train_models(df, uploaded=True)
    return jsonify(
        message="CSV loaded and supported models retrained.", rows=int(len(df)),
        yield_trained=yield_model is not None, model_note=model_note,
    )


@app.post("/api/clean")
def clean():
    global df, feature_scaling
    body = request.get_json(silent=True) or {}
    action = body.get("action")
    before = len(df)
    missing_before = int(df.isna().sum().sum())
    duplicates_before = int(df.duplicated().sum())
    work = df.copy()
    if action == "missing":
        for col in work.select_dtypes(include=np.number):
            median = work[col].median()
            if pd.notna(median):
                work[col] = work[col].fillna(median)
        for col in work.select_dtypes(exclude=np.number):
            if work[col].isna().any():
                modes = work[col].mode(dropna=True)
                work[col] = work[col].fillna(modes.iloc[0] if not modes.empty else "Unknown")
    elif action == "duplicates":
        work = work.drop_duplicates()
    elif action == "outliers":
        for col in work.select_dtypes(include=np.number):
            q1, q3 = work[col].quantile([.25, .75])
            iqr = q3 - q1
            if pd.notna(iqr) and iqr > 0:
                work = work[work[col].between(q1 - 3 * iqr, q3 + 3 * iqr)]
    elif action == "scale":
        if feature_scaling is None:
            feature_scaling = {}
            for col in FEATURES:
                values = pd.to_numeric(work[col], errors="coerce")
                mean = values.mean()
                std = values.std()
                if pd.notna(mean) and pd.notna(std) and std > 0:
                    feature_scaling[col] = {"mean": float(mean), "std": float(std)}
                    work[col] = (values - mean) / std
            SCALE_FILE.write_text(json.dumps(feature_scaling), encoding="utf-8")
    elif action == "encode":
        for col in work.select_dtypes(exclude=np.number):
            work[col] = work[col].astype("category").cat.codes
    else:
        return jsonify(error="Unknown cleaning operation."), 400

    with STATE_LOCK:
        df = work.reset_index(drop=True)
        persist_dataset(df)
        train_models(df)
    return jsonify(
        before_rows=int(before), after_rows=int(len(df)), missing_before=missing_before,
        missing_after=int(df.isna().sum().sum()), duplicates_before=duplicates_before,
        duplicates_after=int(df.duplicated().sum()), removed=int(before - len(df)),
        message=f"{action.title()} operation applied to the active dataset.",
    )


@app.get("/api/eda")
def eda():
    numeric = df.select_dtypes(include=np.number)
    column = request.args.get("column")
    if column not in numeric.columns:
        column = numeric.columns[0] if len(numeric.columns) else None
    stats = {}
    if column:
        values = numeric[column].dropna()
        histogram = np.histogram(values.to_numpy(dtype=float), bins=12) if len(values) else (np.zeros(12, dtype=int), np.linspace(0, 1, 13))
        mode_values = values.mode()
        def number_or_none(value):
            return float(value) if pd.notna(value) and np.isfinite(value) else None
        stats = {
            "column": column, "count": int(values.count()),
            "mean": number_or_none(values.mean()), "median": number_or_none(values.median()),
            "mode": number_or_none(mode_values.iloc[0]) if not mode_values.empty else None,
            "variance": number_or_none(values.var()), "std": number_or_none(values.std()),
            "q1": number_or_none(values.quantile(.25)), "q3": number_or_none(values.quantile(.75)),
            "min": number_or_none(values.min()), "max": number_or_none(values.max()),
            "hist": [histogram[0].astype(int).tolist(), histogram[1].astype(float).tolist()],
        }
    correlation = numeric.corr(numeric_only=True).round(3).fillna(0)
    categories = df[TARGET].value_counts().head(12) if TARGET in df else pd.Series(dtype=int)
    scatter_x = pd.to_numeric(df["rainfall"], errors="coerce").fillna(0).head(160).tolist() if "rainfall" in df else []
    scatter_y = pd.to_numeric(df[YIELD], errors="coerce").fillna(0).head(160).tolist() if YIELD in df else []
    return jsonify(
        stats=stats, numeric=list(numeric.columns),
        correlation={"labels": list(correlation.columns), "values": correlation.values.tolist()},
        crop_bar={"labels": categories.index.astype(str).tolist(), "values": categories.astype(int).tolist()},
        scatter={"x": scatter_x, "y": scatter_y}, rows=int(len(df)),
    )


@app.post("/api/probability")
def probability():
    body = request.get_json(silent=True) or {}
    event = str(body.get("event", "")).strip()
    given = str(body.get("given", "")).strip()
    if TARGET not in df or not event:
        return jsonify(error="Enter a crop label to calculate its probability."), 400
    labels = df[TARGET].astype(str)
    count = int((labels == event).sum())
    result = {"p_event": round(count / max(1, len(df)), 4), "p_given": None,
              "conditional": None, "bayes": None, "count": count, "total": int(len(df))}
    if given and given in df.columns:
        subset = df[df[given].astype(str) == str(body.get("value", ""))]
        result["conditional"] = round(float((subset[TARGET].astype(str) == event).mean()), 4) if len(subset) else None
    return jsonify(result)


def parse_prediction_values(body):
    try:
        values = {key: float(body[key]) for key in FEATURES}
    except (TypeError, KeyError, ValueError):
        return None, "Enter a valid number for every soil and weather field."
    for key, (low, high) in LIMITS.items():
        if not np.isfinite(values[key]) or not low <= values[key] <= high:
            return None, f"{key} must be between {low} and {high}."
    return values, None


@app.post("/api/crop")
def crop_predict():
    body = request.get_json(silent=True) or {}
    values, error = parse_prediction_values(body)
    if error:
        return jsonify(error=error), 400
    if crop_model is None:
        return jsonify(error="A crop model is not available. Upload a labelled CSV with the required columns."), 400
    probabilities = crop_model.predict_proba(prediction_frame(values))[0]
    classes = crop_model.classes_
    order = np.argsort(probabilities)[::-1][:3]
    result = [{"crop": str(classes[index]), "confidence": round(float(probabilities[index]) * 100, 1)} for index in order]
    save_history("Crop recommendation", values, result)
    return jsonify(recommendations=result, note="Scores are model probabilities, not guaranteed field outcomes.")


@app.post("/api/yield")
def predict_yield():
    body = request.get_json(silent=True) or {}
    values, error = parse_prediction_values(body)
    if error:
        return jsonify(error=error), 400
    if yield_model is None:
        return jsonify(error=f"Yield model unavailable: dataset needs at least 30 complete rows with numeric {YIELD}."), 400
    prediction = float(yield_model.predict(prediction_frame(values))[0])
    result = {
        "yield_t_ha": round(prediction, 2), "metrics": yield_metrics,
        "note": "Estimate based on the active dataset; not a guaranteed yield.",
    }
    save_history("Yield prediction", values, result)
    return jsonify(result)


@app.post("/api/fertilizer")
def fertilizer():
    body = request.get_json(silent=True) or {}
    crop = str(body.get("crop", "")).strip()
    try:
        nitrogen, phosphorus, potassium = [float(body[key]) for key in ["N", "P", "K"]]
    except (TypeError, KeyError, ValueError):
        return jsonify(error="Enter valid N, P and K values."), 400
    nutrients = [nitrogen, phosphorus, potassium]
    if not crop or any(not np.isfinite(value) or value < 0 or value > 300 for value in nutrients):
        return jsonify(error="Select a crop and enter nutrient values from 0 to 300."), 400
    low = [name for name, value in [("Nitrogen", nitrogen), ("Phosphorus", phosphorus), ("Potassium", potassium)] if value < 35]
    message = "Your entered N-P-K values are not obviously low under this demo threshold." if not low else "Potentially low nutrient indicator(s): " + ", ".join(low) + "."
    advice = {
        "Nitrogen": "Review a locally approved nitrogen source and split-application schedule.",
        "Phosphorus": "Check soil-test phosphorus and locally approved placement guidance.",
        "Potassium": "Check soil-test potassium and crop-specific local recommendations.",
    }
    result = {
        "crop": crop, "indicators": low, "summary": message,
        "guidance": [advice[item] for item in low] if low else ["Use a soil test and the local agriculture department recommendation before applying fertilizer."],
        "disclaimer": "Educational screening only; thresholds are simplified and are not a fertilizer dose prescription.",
    }
    save_history("Fertilizer advisory", body, result)
    return jsonify(result)


@app.get("/api/cluster")
def cluster():
    columns = [col for col in FEATURES if col in df.columns]
    values = df[columns].apply(pd.to_numeric, errors="coerce")
    values = values.fillna(values.median()).fillna(0)
    if len(values) < 4 or len(columns) != len(FEATURES):
        return jsonify(error="At least four records and all seven soil/weather features are needed for clustering."), 400
    scaled = StandardScaler().fit_transform(values)
    ks = list(range(2, min(8, len(values) - 1) + 1))
    inertia = [round(float(KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled).inertia_), 2) for k in ks]
    cluster_count = min(4, len(values))
    labels = KMeans(n_clusters=cluster_count, random_state=42, n_init=10).fit_predict(scaled)
    counts = pd.Series(labels).value_counts().sort_index().astype(int).tolist()
    return jsonify(
        k=cluster_count, counts=counts,
        elbow={"k": ks, "inertia": inertia},
        message="Clusters are statistical similarities in standardized soil/weather data, not official farm categories.",
    )


@app.get("/api/compare")
def compare():
    return jsonify(models=model_metrics, yield_metrics=yield_metrics, labels=crop_classes, note=model_note)


@app.get("/api/history")
def history():
    with db_connect() as con:
        rows = con.execute(
            "SELECT id, created_at, task, input_json, result_json FROM history ORDER BY id DESC LIMIT 100"
        ).fetchall()
    return jsonify(items=[
        {"id": row[0], "created_at": row[1], "task": row[2],
         "input": json.loads(row[3]), "result": json.loads(row[4])}
        for row in rows
    ], storage_note=STORAGE_NOTE)


@app.get("/api/report")
def report():
    with db_connect() as con:
        rows = con.execute(
            "SELECT created_at, task, input_json, result_json FROM history ORDER BY id DESC"
        ).fetchall()
    lines = [
        "AgriSense AI - Project Activity Report",
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Dataset rows: {len(df)}", f"Dataset columns: {len(df.columns)}",
        f"Dataset note: {model_note}", f"Storage note: {STORAGE_NOTE}", "", "PREDICTION HISTORY",
    ]
    for row in rows:
        lines.extend([f"{row[0]} | {row[1]}", f"Input: {row[2]}", f"Result: {row[3]}", ""])
    buffer = io.BytesIO("\n".join(lines).encode("utf-8"))
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="agrisense_report.txt", mimetype="text/plain")


@app.get("/api/weather")
def weather():
    city = request.args.get("city", "Lahore").strip()
    if not city or len(city) > 80:
        return jsonify(error="Enter a city name (up to 80 characters)."), 400
    try:
        geocoding_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"}, timeout=12,
        )
        geocoding_response.raise_for_status()
        geocoding = geocoding_response.json()
        if not geocoding.get("results"):
            return jsonify(error="City not found. Try another spelling."), 404
        place = geocoding["results"][0]
        forecast_response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"], "longitude": place["longitude"],
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max",
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "timezone": "auto", "forecast_days": 7,
            }, timeout=12,
        )
        forecast_response.raise_for_status()
        forecast = forecast_response.json()
        return jsonify(
            place={"name": place["name"], "country": place.get("country", "")},
            current=forecast.get("current", {}), daily=forecast.get("daily", {}),
            advice="Check forecast rainfall and soil moisture before irrigation. If useful rainfall is expected, reassess the irrigation schedule; avoid irrigating solely from this generic forecast.",
        )
    except (requests.RequestException, ValueError, KeyError) as exc:
        app.logger.warning("Weather service request failed: %s", exc)
        return jsonify(error="Weather service is temporarily unavailable. Check your internet connection and try again."), 502


@app.errorhandler(413)
def too_large(_error):
    return jsonify(error="CSV is too large. Maximum upload size is 4 MB on this deployment."), 413


@app.errorhandler(HTTPException)
def http_error(error):
    if request.path.startswith("/api/"):
        return jsonify(error=error.description), error.code
    return error


@app.errorhandler(Exception)
def unhandled(error):
    app.logger.exception("Unhandled application error: %s", error)
    return jsonify(error="The server could not complete that request. Check your input and try again."), 500


initialize()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
