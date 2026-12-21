# Exploratory Data Analysis (EDA) & Feature Engineering — Food Delivery Dataset

## Project Overview
This project performs **Exploratory Data Analysis (EDA)** and **Feature Engineering** on a real-world Indian urban food delivery dataset (`train.csv`). The goal is to clean raw operational logs, uncover the key factors driving delivery times (`Time_taken(min)`), and transform raw strings, timestamps, and GPS coordinates into clean, leakage-free features ready for downstream analysis or machine learning.

## Dataset Source
* **Platform:** Kaggle
* **Dataset:** Food Delivery Dataset (`gauravmalik26/food-delivery-dataset`)
* **Link:** https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset
* **Original Dimensions:** 45,593 rows × 20 columns (`train.csv`)

## Objectives
1. Load and inspect the dataset's dimensions, data types, summary statistics, and memory usage using Python and Pandas.
2. Identify and clean data quality issues (hidden string nulls, trailing whitespace, duplicates, typos, invalid ratings, negative coordinates, and outliers).
3. Perform univariate, bivariate, and multivariate analysis with clear visualizations.
4. Engineer 10 meaningful, leakage-free features and encode categorical variables.
5. Validate the final dataset and export it as a clean CSV (`food_delivery_processed.csv`).

## Methodology
1. **Data Quality Assessment & Cleaning:**
   * Stripped trailing spaces and converted hidden text nulls (`'NaN '`, `'conditions NaN'`) into true `np.nan`.
   * Checked and removed exact duplicate rows.
   * Fixed column/value typos (`Time_Orderd` → `Time_Ordered`, `'Metropolitian'` → `'Metropolitan'`), extracted integer minutes from `Time_taken(min)`, and stripped `'conditions '` from weather labels.
   * Removed invalid ratings (`> 5.0`) and corrected sign-flip negative Indian GPS coordinates using `abs()`.
   * Handled missing values by dropping rows with missing order/pickup timestamps (~3.8%), using **median** imputation for skewed numerical columns (`Delivery_person_Age`, `Delivery_person_Ratings`), and **mode** imputation for categorical columns.
   * Checked outliers using the **IQR method** (`np.quantile`) and boxplots (retaining genuine low driver ratings).
2. **Exploratory Data Analysis (EDA):**
   * Analyzed numerical distributions, category averages (`groupby`), correlation matrix, and 5 focused visualizations (Boxplot, Histogram + KDE, Bar Chart, Correlation Heatmap, and Multivariate Scatter Plot).
3. **Feature Engineering & Encoding:**
   * Created 10 leakage-free features from dates, timestamps, IDs, coordinates, and categories.
   * Applied ordinal `.map()` to `Road_traffic_density` and `OneHotEncoder` to nominal categories.

## Key Findings
* **Hidden Nulls:** Standard `.isnull().sum()` initially showed 0 nulls until trailing spaces and `'NaN '` strings were cleaned.
* **Delivery Time Distribution:** Delivery times range from 10 to 54 minutes, peaking around ~26 minutes.
* **Traffic Congestion:** `Jam` traffic averages ~31 minutes — roughly 10 minutes slower than `Low` traffic (~21 minutes).
* **Festival Surges:** Although only ~2% of orders occur during festivals, average delivery time jumps past 45 minutes.
* **Multiple Deliveries & Driver Metrics:** Batched deliveries (`multiple_deliveries`) and older driver ages correlate positively with delivery time, while higher `Delivery_person_Ratings` and better `Vehicle_condition` correlate with faster deliveries.
* **Weather & Area Type:** `Sunny` weather is fastest, while `Fog`/`Cloudy` combined with `Jam` traffic creates the worst delays. `Semi-Urban` areas (<1% of orders) experience the longest average delivery times (~49 min).

## Engineered Features (10 Features + One-Hot Encoding)
1. `Order_Day` — Day extracted from `Order_Date`.
2. `Order_Month` — Month extracted from `Order_Date`.
3. `Order_Hour` — Hour extracted from `Time_Ordered`.
4. `Order_Prep_Time_min` — Pickup time minus order time in minutes (handles midnight rollover).
5. `Is_Peak_Hour` — Binary flag (`1` for lunch 12–14 / dinner 19–22 rush, else `0`).
6. `City_Code` — City prefix extracted from `Delivery_person_ID` before `'RES'`.
7. `Distance_km` — Approximate Euclidean trip distance (`1° ≈ 111 km`) with GPS glitches (`> 50 km`) removed.
8. `Distance_Category` — Binned into `Short` (≤ 5 km), `Medium` (5–12 km), and `Long` (> 12 km).
9. `Traffic_Level` — Ordinal encoding (`Low`: 1, `Medium`: 2, `High`: 3, `Jam`: 4).
10. `City_Avg_Distance` — Leakage-free group average of `Distance_km` per `City_Code` merged via `pd.merge()`.
* **One-Hot Encoding:** Applied `OneHotEncoder` to `Weather_conditions`, `Type_of_vehicle`, `City`, `Festival`, and `Distance_Category`.

## Repository Contents
* `food_delivery_eda_fe.ipynb` — Complete, reproducible Jupyter Notebook.
* `train.csv` — Original raw Kaggle dataset.
* `food_delivery_processed.csv` — Final cleaned and feature-engineered dataset.
* `README.md` — Project overview and documentation.

## How to Run
1. Install the required Python libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
2. Ensure `train.csv` is in the same folder as the `.ipynb` notebook.
3. Open and run all cells from top to bottom in Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook food_delivery_eda_fe.ipynb
   ```