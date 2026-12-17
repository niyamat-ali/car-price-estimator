# ONE-CELL PIPELINE: Used Car Price Estimator
# Drive CSV -> cleaning -> strict split -> 4 models -> importance -> files for the Streamlit app
# Paste into ONE Colab cell and run. Edit CSV_PATH if your file has a different name or folder.
import os, glob, json, joblib
import numpy as np
import pandas as pd
import sklearn, xgboost
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

try:
    from google.colab import drive, files
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

CSV_PATH = os.environ.get("CARS_CSV", "/content/drive/MyDrive/vehicles.csv")
RUN_RANDOM_FOREST = True      # set False to save about 10-20 minutes
DATA_YEAR = 2021              # the listings were posted in April-May 2021

# ------------------------------------------------------------ 1. Load
if IN_COLAB:
    drive.mount("/content/drive")
if not os.path.exists(CSV_PATH):
    found = glob.glob("/content/drive/MyDrive/**/vehicles*.csv", recursive=True)
    if not found:
        raise FileNotFoundError("vehicles.csv not found in Drive. Set CSV_PATH to the right path.")
    CSV_PATH = found[0]
print("Reading:", CSV_PATH)
use = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer",
       "title_status", "transmission", "VIN", "drive", "type", "paint_color", "state",
       "lat", "long", "posting_date"]
df = pd.read_csv(CSV_PATH, usecols=use)
funnel = [["Raw listings", len(df)]]

# ------------------------------------------------------------ 2. Clean
ok = df["VIN"].str.len() == 17                      # one car = one listing (keep the newest post)
df = pd.concat([df[~ok], df[ok].sort_values("posting_date").drop_duplicates("VIN", keep="last")])
funnel.append(["One listing per car (VIN)", len(df)])
df = df[~df["title_status"].isin(["salvage", "parts only", "missing"])]
funnel.append(["Excluded salvage / parts", len(df)])
df = df[df["price"].between(1_000, 100_000)]
funnel.append(["Price $1,000 to $100,000", len(df)])
df = df[df["year"].between(1990, 2022)]
funnel.append(["Model year 1990 to 2022", len(df)])
df = df[df["odometer"].isna() | (df["odometer"] <= 500_000)]
funnel.append(["Odometer up to 500,000 mi", len(df)])

cols = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer",
        "title_status", "transmission", "drive", "type", "paint_color", "state", "lat", "long"]
cars = df[cols].copy()
cars["car_age"] = (DATA_YEAR - cars["year"]).clip(lower=0)
cars["model"] = cars["model"].str.lower().str.strip()
text_cols = ["manufacturer", "model", "condition", "cylinders", "fuel", "title_status",
             "transmission", "drive", "type", "paint_color"]
cars[text_cols] = cars[text_cols].fillna("unknown")

# Newer cars listed at about $1,000 look like down-payment placeholders, not real prices
bad = (cars["car_age"] <= 8) & (cars["price"] <= 1500)
cars = cars[~bad].copy()
funnel.append(["Removed placeholder prices", len(cars)])
cars["log_price"] = np.log1p(cars["price"])
print("Clean data:", cars.shape)
for step in funnel:
    print(f"  {step[0]:<32}{step[1]:>10,}")

# ------------------------------------------------------------ 3. Strict split
key = (cars["manufacturer"] + "|" + cars["model"] + "|" + cars["year"].astype(int).astype(str)
       + "|" + cars["odometer"].fillna(-1).astype(int).astype(str))
groups = pd.factorize(key)[0]                        # identical cars stay on one side of the split
X = cars.drop(columns=["price", "log_price", "year"])
y = cars["log_price"]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
X_train, X_test = X.iloc[tr].copy(), X.iloc[te].copy()
y_train, y_test = y.iloc[tr], y.iloc[te]

common = X_train["model"].value_counts()
common = common[common >= 10].index                  # rare models become "other" (training counts only)
for d in (X_train, X_test):
    d["model"] = d["model"].where(d["model"].isin(common), "other")
print("Train/test:", X_train.shape, X_test.shape, "| models kept:", X_train["model"].nunique())

# ------------------------------------------------------------ 4. Models
num_cols = ["odometer", "car_age", "lat", "long"]
cat_cols = ["manufacturer", "model", "condition", "cylinders", "fuel", "title_status",
            "transmission", "drive", "type", "paint_color", "state"]
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                      ("sc", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

def score(name, fitted):
    pr = fitted.predict(X_test)
    t, p = np.expm1(y_test), np.expm1(pr)
    return {"Model": name,
            "R² (log price)": round(float(r2_score(y_test, pr)), 3),
            "RMSE (log)": round(float(np.sqrt(mean_squared_error(y_test, pr))), 3),
            "MAE (USD)": int(np.mean(np.abs(t - p))),
            "Median % error": round(float(np.median(np.abs(t - p) / t) * 100), 1)}

def fit(model):
    return Pipeline([("prep", clone(prep)), ("model", model)]).fit(X_train, y_train)

comparison = [score("Dummy (median)", fit(DummyRegressor(strategy="median"))),
              score("Linear Regression", fit(LinearRegression()))]
if RUN_RANDOM_FOREST:
    rf = RandomForestRegressor(n_estimators=50, min_samples_leaf=5, max_features=0.3, n_jobs=-1, random_state=42)
    comparison.append(score("Random Forest", fit(rf)))
xgb = fit(XGBRegressor(n_estimators=600, learning_rate=0.1, max_depth=8, subsample=0.8,
                       colsample_bytree=0.5, tree_method="hist", n_jobs=-1, random_state=42))
comparison.append(score("XGBoost (final)", xgb))
print(pd.DataFrame(comparison).to_string(index=False))

# ------------------------------------------------------------ 5. What drives price, and where it fails
sample = X_test.sample(min(5000, len(X_test)), random_state=42)
imp = permutation_importance(xgb, sample, y_test.loc[sample.index], scoring="r2",
                             n_repeats=3, random_state=42, n_jobs=1)
importance = dict(sorted(zip(sample.columns, map(float, imp.importances_mean)), key=lambda kv: -kv[1]))

t, p = np.expm1(y_test.values), np.expm1(xgb.predict(X_test))
e = pd.DataFrame({"t": t, "pe": np.abs(p - t) / t * 100})
e["band"] = pd.cut(e["t"], [0, 5000, 10000, 20000, 40000, 100000],
                   labels=["Under $5k", "$5k-10k", "$10k-20k", "$20k-40k", "$40k+"])
g = e.groupby("band", observed=True)["pe"].agg(["count", "median"])
by_band = [{"band": str(b), "count": int(r["count"]), "median_err": round(float(r["median"]), 1)}
           for b, r in g.iterrows()]

# ------------------------------------------------------------ 6. Export for the app
joblib.dump(xgb, "car_model.joblib", compress=3)
known = X_train[X_train["model"] != "other"]
opts = {"models_by_manufacturer": {m: sorted(gr["model"].unique().tolist()) for m, gr in known.groupby("manufacturer")}}
for c in ["condition", "cylinders", "fuel", "title_status", "transmission", "drive", "type", "paint_color"]:
    opts[c] = sorted(X_train[c].unique().tolist())
ll = X_train.groupby("state")[["lat", "long"]].median()
opts["state_coords"] = {s: [float(r["lat"]), float(r["long"])] for s, r in ll.iterrows()}
err = y_test.values - xgb.predict(X_test)
opts["meta"] = {"q10": float(np.quantile(err, 0.10)), "q90": float(np.quantile(err, 0.90)),
                "n_listings": int(len(cars)), "n_brands": int(cars["manufacturer"].nunique() - 1),
                "n_models": int(len(common)), "comparison": comparison, "final": comparison[-1],
                "importance": importance, "by_band": by_band, "funnel": funnel, "data_year": DATA_YEAR}
with open("car_options.json", "w") as f:
    json.dump(opts, f)
cars.sample(min(40000, len(cars)), random_state=42).to_csv("cars_sample.csv", index=False)
with open("requirements.txt", "w") as f:
    f.write("streamlit>=1.40\nplotly>=5.24\npandas\nnumpy\n"
            f"scikit-learn=={sklearn.__version__}\nxgboost=={xgboost.__version__}\njoblib=={joblib.__version__}\n")

names = ["car_model.joblib", "car_options.json", "cars_sample.csv", "requirements.txt"]
for n in names:
    print(n, round(os.path.getsize(n) / 1e6, 2), "MB")
    if IN_COLAB:
        files.download(n)
print("Done. Upload these 4 files plus app.py to GitHub.")
