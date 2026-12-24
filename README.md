# AgriSense AI

A Flask-based Introduction to Data Science project. Uses Pandas, NumPy, Scikit-learn, SQLite, HTML/CSS/JavaScript and Chart.js. No CNNs or image-based diagnosis are used.

## Run on Windows PowerShell

Run `setup.ps1` from PowerShell in the folder where you want the project created. The setup script creates `.venv`, installs packages, generates the synthetic dataset, trains the models, starts Flask and opens the browser.

For later restarts, open PowerShell in this folder and run:

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open http://127.0.0.1:5000.

## Dataset and uploaded CSV

The default `data/agrisense_synthetic.csv` is artificial classroom data, not a real Pakistan agricultural survey. CSV upload expects numeric `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`, and a categorical `label` crop column. A numeric `yield_t_ha` column enables yield regression. Uploading a CSV replaces the active dataset and retrains supported models.

## Important limitations

Crop probabilities and yield outputs are educational model outputs and are not validated agronomic advice. Fertilizer screening uses intentionally simple demonstration thresholds and does not prescribe application rates. Open-Meteo weather requires internet. Uploaded data is not automatically considered Pakistan-specific.
