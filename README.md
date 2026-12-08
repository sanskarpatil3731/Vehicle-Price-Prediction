# AI-Based Vehicle Price Prediction System
### MCA Mini Project | Python + Scikit-Learn + XGBoost

---

## FOLDER STRUCTURE

```
vehicle_price_prediction/
│
├── data/
│   └── car_data.csv              ← dataset (8000 cars, 11 features)
│
├── models/
│   ├── best_model.pkl            ← saved best model (auto-generated)
│   └── preprocessor.pkl          ← saved encoders + scaler (auto-generated)
│
├── output/
│   ├── chart1_model_comparison.png
│   ├── chart2_feature_importance.png
│   ├── chart3_top10_expensive.png
│   ├── chart4_actual_vs_predicted.png
│   ├── chart5_price_distribution.png
│   ├── chart6_correlation_heatmap.png
│   └── all_predictions.csv
│
├── vehicle_price_model.py        ← MAIN FILE (run this)
├── requirements.txt
└── README.md
```

---

## HOW TO RUN (Step by Step)

### Step 1 — Open the folder in VS Code
```
File → Open Folder → select  vehicle_price_prediction/
```

### Step 2 — Open a Terminal inside VS Code
```
Terminal → New Terminal   (or press Ctrl + `)
```

### Step 3 — Create a Python virtual environment (recommended)
```bash
python -m venv venv
```
Then activate it:
- **Windows:**  `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### Step 4 — Install all required packages
```bash
pip install -r requirements.txt
```

### Step 5 — Run the project
```bash
python vehicle_price_model.py
```

That's it! The script will:
- Load and explore the dataset
- Preprocess all features
- Train 4 ML models (Random Forest, XGBoost, Gradient Boosting, Decision Tree)
- Print feature importance in the terminal
- Print sample predictions for 10 cars
- Show Top 10 most expensive cars predicted by AI
- Save 6 dark-themed charts to the `output/` folder
- Save all predictions to `output/all_predictions.csv`
- Save the best model to `models/best_model.pkl`

---

## WHAT EACH STEP DOES

| Step | Description |
|------|-------------|
| Step 1 | Load dataset, print shape, sample rows, brand distribution |
| Step 2 | Label encode text columns, apply StandardScaler, 80/20 split |
| Step 3 | Train Random Forest, XGBoost, Gradient Boosting, Decision Tree |
| Step 4 | Show feature importance (which features affect price most) |
| Step 5 | Sample predictions for 5 cars (budget to luxury) |
| Step 6 | Top 10 most expensive predicted cars from test set |
| Step 7 | Generate 6 charts saved as PNG in output/ folder |
| Step 8 | predict_car() demo — predict any car on demand |
| Step 9 | Save all 1600 test predictions to all_predictions.csv |

---

## PREDICT ANY CAR (Custom Usage)

In `vehicle_price_model.py`, scroll to **Step 8** and call `predict_car()`:

```python
predict_car(
    brand        = "Honda",
    model_name   = "City",
    year         = 2022,
    mileage      = 17.8,
    fuel_type    = "Petrol",
    transmission = "Automatic",
    engine_cc    = 1498,
    max_power    = 121,
    seats        = 5,
    owner_type   = "First Owner"
)
```

**Output:**
```
  ┌────────────────────────────────────────────┐
  │  Car      : Honda City (2022)             │
  │  Score    : ₹9.20 L predicted price       │
  │  Level    : 🔵 Premium Car (8L – 20L)      │
  │  Mileage  : 17.8 kmpl  |  Fuel : Petrol   │
  │  Engine   : 1498 CC    |  Power: 121 bhp  │
  │  Owner    : First Owner                   │
  └────────────────────────────────────────────┘
```

---

## PRICE LEVELS

| Price Range | Label |
|-------------|-------|
| Under ₹3 Lakh | 🟢 Budget Car |
| ₹3L – ₹8L | 💰 Mid-Range Car |
| ₹8L – ₹20L | 🔵 Premium Car |
| Above ₹20L | 💎 Luxury Car |

---

## DATASET FEATURES

| Column | Type | Description |
|--------|------|-------------|
| Brand | Text | Car manufacturer (Maruti, BMW, etc.) |
| Model | Text | Car model name |
| Year | Number | Manufacturing year (2005–2023) |
| Mileage | Float | Fuel efficiency (kmpl or km/charge) |
| Fuel_Type | Text | Petrol / Diesel / CNG / Electric / Hybrid |
| Transmission | Text | Manual / Automatic / Semi-Automatic |
| Engine_CC | Integer | Engine displacement in CC |
| Max_Power | Integer | Max power output in bhp |
| Seats | Integer | Number of seats |
| Owner_Type | Text | First / Second / Third / Fourth+ Owner |
| **Selling_Price** | Integer | **Target variable — price in ₹** |

---

## ML MODELS USED

| Model | Type | Key Feature |
|-------|------|-------------|
| Random Forest | Ensemble | Many decision trees averaged |
| XGBoost | Gradient Boosting | Optimized boosting algorithm |
| Gradient Boosting | Ensemble | Sequential error correction |
| Decision Tree | Tree | Single interpretable tree |

---

## CHARTS GENERATED

| File | Description |
|------|-------------|
| chart1_model_comparison.png | MAE, RMSE, R² side-by-side for all 4 models |
| chart2_feature_importance.png | Which features impact price prediction most |
| chart3_top10_expensive.png | Top 10 most expensive cars predicted by AI |
| chart4_actual_vs_predicted.png | Scatter plot of actual vs predicted prices |
| chart5_price_distribution.png | Histogram of all vehicle prices in dataset |
| chart6_correlation_heatmap.png | Heatmap of feature correlations |

---

## REQUIREMENTS

- Python 3.8 or above
- pip (Python package manager)
- VS Code (recommended editor)

---

## TROUBLESHOOTING

**Problem:** `ModuleNotFoundError: No module named 'xgboost'`  
**Fix:** Run `pip install -r requirements.txt` again

**Problem:** `FileNotFoundError: data/car_data.csv`  
**Fix:** Make sure `car_data.csv` is inside the `data/` folder

**Problem:** Charts not showing (no window opens)  
**Fix:** This is normal — charts are saved to `output/` folder, not displayed as popups. Open the PNG files directly.

---

*MCA Mini Project | Government College of Engineering, Karad | 2025–26*
