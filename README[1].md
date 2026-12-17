# House Price Prediction — Streamlit App

A Streamlit web application that predicts house prices using a Random Forest
Regression model. It is intended to run with your `Housing.csv` dataset and
the working `app.py` code.

## 1. Project structure

Keep these files together in one folder:

```text
House_Price_Prediction/
├── app.py
├── Housing.csv
├── requirements.txt
└── README.md
```

- `app.py` — Streamlit application and machine-learning pipeline.
- `Housing.csv` — housing dataset.
- `requirements.txt` — required Python packages.
- `README.md` — these setup and usage instructions.

## 2. Requirements

- Python 3.9 or newer
- pip
- VS Code, PyCharm, or another Python editor

## 3. Setup in VS Code

1. Create a folder named `House_Price_Prediction`.
2. Save your working Python code as `app.py` in that folder.
3. Copy `Housing.csv` into the same folder. Keep the filename exactly `Housing.csv`.
4. Save `requirements.txt` in the same folder.
5. Open the folder in VS Code.
6. Select **Terminal → New Terminal**.

### Optional: create a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install the packages

Run these commands from the project folder:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your system uses `py` or `python3` instead of `python`, use that command
consistently for both installation and launch.

## 5. Run the application

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal. It is usually:

```text
http://localhost:8501
```

To stop the app, press `Ctrl+C` in the terminal.

## 6. Application pages

1. **Home** — project introduction, dataset size, average price, average area.
2. **Dataset** — data preview, descriptive statistics, missing-value counts,
   and a price chart.
3. **Price Prediction** — enter property details and submit the form to get
   an estimated price.
4. **Model Performance** — R², MAE, RMSE, and feature importance.

The model is trained from the CSV when the app starts. It uses an 80/20
train/test split.

## 7. Dataset columns

The code expects a numeric target column named `price` and these feature
columns:

- `area`
- `bedrooms`
- `bathrooms`
- `stories`
- `parking`
- `mainroad`
- `guestroom`
- `basement`
- `hotwaterheating`
- `airconditioning`
- `prefarea`
- `furnishingstatus`

Keep the CSV in the same folder as `app.py`. If you rename or remove columns,
update the prediction form in `app.py` to match.

## 8. Troubleshooting

### `Housing.csv not found`

Make sure `Housing.csv` is beside `app.py` and the filename is spelled exactly
as shown.

### `ModuleNotFoundError`

Activate the correct virtual environment, then run:

```bash
python -m pip install -r requirements.txt
```

### `streamlit is not recognized`

Launch Streamlit through Python:

```bash
python -m streamlit run app.py
```

### Port 8501 is already in use

Use another port:

```bash
python -m streamlit run app.py --server.port 8502
```

Then open `http://localhost:8502`.

### Prediction form reports a missing column

Check that the CSV contains every feature listed in section 7, with the exact
same spelling, and that the target column is named `price`.

## 9. Important note

The prediction is a model estimate, not a formal property valuation. The app
reports prices in the same units as the dataset's `price` column; it does not
assign a currency.
