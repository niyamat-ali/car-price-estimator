# 🚗 AutoWorth: Used Car Price Estimator

A machine learning web app that estimates the asking price of a used car in the US from its brand, model, age, mileage, condition and location, with a likely price range and interactive market charts.

**Live demo:** https://car-price-estimator-analyzer.streamlit.app/

<!-- Add 2-3 screenshots: create an "images" folder, upload them, and uncomment the lines below
![Home](images/home.png)
![Price Estimator](images/estimator.png)
![Market Explorer](images/explorer.png)
-->

---

## Why this project

Used car listings are messy. Sellers type any price they like, the same car is reposted many times, and important details are often missing. This project takes a large, real, messy dataset, cleans it carefully, compares several models with an honest test, and ships the best one as a web app anyone can use.

## Key results

Evaluated on **46,240 listings the model never saw**, with identical cars kept on one side of the train/test split:

| Model | R² (log price) | RMSE (log) | MAE (USD) | Median % error |
|---|---|---|---|---|
| Dummy (always predicts the median) | -0.001 | 0.843 | 9,570 | 55.0% |
| Linear Regression | 0.789 | 0.387 | 3,690 | 17.4% |
| Random Forest | fill in from your Colab output | | | |
| **XGBoost (final)** | **0.847** | **0.329** | **3,055** | **15.2%** |

- Half of the predictions are within about **15%** of the listed price, compared with 55% for guessing the median.
- On average the estimate is off by about **USD 3,055**.
- Car age (importance 0.52) and mileage (0.22) drive the price far more than anything else.

## App features

- **Price Estimator:** choose brand, model, year, mileage, condition, fuel and state. Get an estimate, a likely range, and charts showing how the price would change with mileage and age, and where it sits among similar listings.
- **Market Explorer:** depreciation by brand, most expensive brands, price by body type and fuel, a mileage vs price heatmap, and a map of prices by state.
- **Model Performance:** model comparison, what drives price, and where the model is more or less accurate.
- **About:** data source, method and limitations.

## Dataset

- **Source:** Craigslist used vehicle listings (US), scraped by Austin Reese and shared on [Kaggle](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data). I used the copy on [Zenodo](https://zenodo.org/records/10457828), which is licensed **CC BY 4.0**.
- **Size:** 426,880 rows and 26 columns, posted between 4 April and 5 May 2021.
- **Note:** these are **asking prices in US dollars**, not final sale prices, and used car prices moved a lot in 2021.

## Methodology

### 1. Data cleaning

| Step | Listings remaining |
|---|---|
| Raw file | 426,880 |
| One listing per car (deduplicated by VIN, newest post kept) | 279,715 |
| Excluded salvage, parts-only and missing-title cars | 275,218 |
| Price between $1,000 and $100,000 | 243,784 |
| Model year 1990 to 2022 | 232,187 |
| Odometer up to 500,000 miles (or missing) | 231,472 |
| Removed placeholder prices (see below) | **230,776** |

What I found in the raw data:
- The mean price was about 75,000 but the median only about 14,000, because of fake prices up to 3.7 billion dollars. So I judged the data by medians and percentiles.
- 32,895 listings had a price of 0, and many others were placeholders.
- 147,574 VINs appeared more than once, meaning the same car was posted repeatedly. If copies landed in both train and test sets, the score would be inflated, so duplicates were removed first.
- `county` was 100% empty and `size` 72% empty, so both were dropped. Columns with moderate gaps (condition, cylinders, drive, colour) were kept, with "unknown" as its own category.

### 2. Looking at the worst errors

After the first models, I examined the biggest mistakes. All ten were **newer cars listed at about $1,000**, while the model predicted $30K to $66K. These looked like down-payment placeholders rather than real prices. I counted them first (they were small in number), then defined a rule on plausibility, not on score: **cars aged 8 years or less priced at $1,500 or under were removed (696 listings, 0.30% of the data).**

Effect of the rule: R² rose from 0.828 to 0.847 for XGBoost, but the typical error only moved from 15.5% to 15.2%. So the model's everyday accuracy was already fine, and the rule mainly made the score more trustworthy. Test sets differ slightly between the two runs, so the comparison is approximate.

### 3. Features

- `car_age` (2021 minus model year)
- Mileage, brand, model, condition, cylinders, fuel, drive, body type, colour, title status, transmission, state and coordinates
- The `model` column had about 22,900 messy values, so models with fewer than 10 training listings were grouped as "other" (using training counts only)
- Median imputation for missing mileage and coordinates, with missing-value indicators, and one-hot encoding for categories, all inside a scikit-learn `Pipeline`

The target is **log(price)** because prices are heavily right-skewed. Predictions are converted back to dollars.

### 4. Evaluation and avoiding leakage

Cars with the same brand, model, year and mileage were treated as one group and kept on the same side of the train/test split (184,536 train, 46,240 test). About 38% of listings had no VIN, so this grouping also protects against reposts that VIN-based deduplication could not catch.

### 5. What drives the price

Permutation importance on the final model:

| Feature | Importance |
|---|---|
| Car age | 0.523 |
| Mileage | 0.216 |
| Fuel | 0.077 |
| Model | 0.060 |
| Brand | 0.059 |
| Cylinders | 0.052 |
| Drive | 0.037 |
| Body type | 0.029 |
| Condition | 0.028 |
| Location (longitude, latitude, state) | 0.004 to 0.013 |

## Limitations

- Prices are 2021 US asking prices, a period of unusual used car inflation.
- Trim level, accident history and seller type (dealer or private) are not in the data, so similar-looking cars can still differ in price.
- Cheaper cars have larger percentage errors (about 25% under $5,000 in my first run, against about 13% to 14% between $10,000 and $40,000), because a small dollar mistake is a bigger share of a low price.
- Some suspicious listings, especially on older cars, may remain.
- Exotic and collector cars were excluded, so estimates for them are not reliable.
- This is a learning project, not a professional valuation.

## Project structure

```
car-price-estimator/
├── app.py                       # Streamlit web app
├── colab_cars_pipeline.py       # Full pipeline: cleaning, training, comparison, export
├── requirements.txt             # Dependencies (model libraries pinned)
├── car_model.joblib             # Trained XGBoost pipeline
├── car_options.json             # Dropdown options, error range, model results
├── cars_sample.csv              # 40,000-listing sample used for the charts
├── .streamlit/
│   └── config.toml              # Dark theme
├── assets/                      # Optional: hero.jpg and background.jpg
└── README.md
```

## Run it locally

```bash
git clone https://github.com/your-username/car-price-estimator.git
cd car-price-estimator
pip install -r requirements.txt
streamlit run app.py
```

## Reproduce the model

1. Download the dataset (`vehicles.csv`) from [Zenodo](https://zenodo.org/records/10457828) and put it in Google Drive.
2. Open Google Colab, paste `colab_cars_pipeline.py` into one cell, set `CSV_PATH` if needed, and run it.
3. It cleans the data, trains and compares four models, and downloads the files the app needs.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Plotly, Streamlit, joblib, Google Colab, GitHub.

## Possible improvements

- Add trim level by extracting it from listing descriptions.
- Add recent listings to reduce the age of the data.
- Use quantile models for better-calibrated price ranges.
- Explain individual predictions with SHAP.

## Author

**Your Name**
[LinkedIn](https://linkedin.com/in/niyamat-ali) | [GitHub]https://github.com/niyamat-ali/car-price-estimator | niyamat.tech@gmail.com

## Acknowledgements

Dataset by Austin Reese (Craigslist used vehicle listings), Zenodo copy under CC BY 4.0.
