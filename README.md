# Jakarta Air Quality Prediction: Time-Series with XGBoost
**by Aisyah Dita Saputri | 2026**

![Time_Series_Forcasting](https://img.shields.io/badge/Time_Series_Forecasting-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-orange)
![Python](https://img.shields.io/badge/Python-green)

## 1. Background
Air pollution in Jakarta is a critical issue significantly impacting public health. Jakarta has ranked third among the 100 cities with the worst air quality, with over 10,000 deaths attributed to air pollution. This project aims to build a predictive model to forecast PM10 levels for the next 7 days, allowing the public and policymakers to take timely preventive actions.

## 2. The Data
The dataset covers the period from 2023 to 2025, sourced from the [satudata.jakarta.go.id](https://satudata.jakarta.go.id) portal. It comprises 4,715 data points from 5 different air quality monitoring stations (DKI1 - DKI5). A sample of the data is shown in the table below:

| Date | Stasiun | PM10 |
| :--- | :---: | :---: |
| 01/01/2023 | DKI1 (Bundaran HI) | 60 |
| 01/01/2023 | DKI2 (Kelapa Gading) | 32 |
| 01/01/2023 | DKI3 (Jagakarsa) | 27 |
| 01/01/2023 | DKI4 (Lubang Buaya) | 22 |
| 01/01/2023 | DKI5 (Kebon Jeruk) | 25 |
| 02/01/2023 | DKI1 (Bundaran HI) | 65 |
| 02/01/2023 | DKI2 (Kelapa Gading) | 24 |
| 02/01/2023 | DKI3 (Jagakarsa) | 30 |
| 02/01/2023 | DKI4 (Lubang Buaya) | 25 |
| 02/01/2023 | DKI5 (Kebon Jeruk) | 24 |
| ... | ... | ... |

## 3. Methodology & Modeling
The systematic research stages are presented in the diagram below:

![Actual vs Predicted](./reports/figures/methodology.png)

1. **Identifikasi Masalah (Problem Statement):** Defining clear problem boundaries to produce outputs aligned with the main objective.
2. **Data Gathering:** Downloading datasets for five monitoring stations (DKI1 to DKI5) and merging them into a single integrated dataset.
3. **Data Preprocessing**: Ensuring data quality before the training process. Procedures include:
* **Filtering:** Restricting data to the research timeframe and relevant columns.
    * **Standardization:** Uniforming station names to ensure only 5 distinct stations exist.
    * **Handling Missing Values:** Using linear interpolation to maintain time-series continuity.
    * **Handling Duplicates:** Checking and removing duplicate entries.
    * **Exploratory Data Analysis (EDA):** Understanding data distribution, trends, and seasonality using statistical visualization. **Note:** Detected outliers were retained as extreme pollution spikes represent crucial information for the model to learn.
4. **Feature Engineering**: 
    * **Sliding Window:** Creating historical data features for 30 days (Lag 1 - Lag 30).
    * **Target Generation:** Creating PM10 targets for the next 7 days.
    * **Encoding:** Applying One-Hot Encoding to convert categorical columns (Station) into numeric format.
5. **Data Splitting**:  
    * **Training Set (80%):** Jan 31, 2023 – Jan 24, 2025.
    * **Test Set (20%):** Jan 25, 2025 – Jul 24, 2025. Used only once for final model evaluation to measure generalization capability. 
6. **Model Training**: Trained using a Direct Strategy with two scenarios:
    * **Baseline Model:** XGBoost with default parameters.
    * **Optimized Model (Final):** Optimized using `RandomizedSearchCV` with TimeSeriesSplit (Expanding Window) validation to prevent data leakage.
7. **Model Evaluation**: Measuring the model's ability to generalize and predict PM10 for a 7 day horizon using RMSE (Root Mean Squared Error) and MAE (Mean Absolute Error).

## 4. Results
The combination of `RandomizedSearchCV` with final adjustments proved effective in enhancing model performance. This is evidenced by the decrease in evaluation metrics on the Test data, where average RMSE dropped from 13.80 (Baseline) to 12.48 (Final), followed by an improvement in average MAE from 11.10 to 10.01.

### Baseline Model Performance (RMSE & MAE)
| Horizon | Train RMSE | Train MAE | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: |
| **H + 1** | 1.71 | 1.20 | 11.91 | 9.48 |
| **H + 2** | 1.76 | 1.23 | 13.00 | 10.38 |
| **H + 3** | 1.85 | 1.31 | 13.93 | 11.10 |
| **H + 4** | 1.77 | 1.26 | 14.07 | 11.34 |
| **H + 5** | 2.14 | 1.52 | 14.32 | 11.67 |
| **H + 6** | 1.90 | 1.36 | 14.71 | 11.83 |
| **H + 7** | 2.00 | 1.43 | 14.71 | 11.90 |
| **Average** | **1.87** | **1.33** | **13.80** | **11.10** |

### Final Model Performance (RMSE & MAE)

| Horizon | Train RMSE | Train MAE | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: |
| **H + 1** | 8.86 | 6.66 | 10.99 | 8.64 |
| **H + 2** | 9.73 | 7.42 | 12.01 | 9.48 |
| **H + 3** | 10.11 | 7.76 | 12.33 | 9.88 |
| **H + 4** | 10.44 | 8.04 | 12.56 | 10.11 |
| **H + 5** | 10.63 | 8.21 | 12.96 | 10.45 |
| **H + 6** | 10.73 | 8.32 | 13.19 | 10.69 |
| **H + 7** | 10.83 | 8.41 | 13.36 | 10.82 |
| **Rata - Rata** | **10.19** | **7.83** | **12.48** | **10.01** |

Furthermore, this optimization significantly addressed overfitting issues. This is indicated by the shrinking gap between Training and Testing performance. The average RMSE gap dropped drastically from 11.93 to 2.29, while the average MAE gap shrank from 9.77 to 2.71.

### Prediction Simulation
As a representative sample, the visualization below shows the prediction for Station DKI1 (Bundaran HI) with a horizon of H+1 (one day ahead).

![Actual vs Predicted](./reports/figures/model_final_actual_vs_predicted_h+1_DKI_1.png)

In contrast to the H+1 prediction, the visual performance of the XGBoost model experiences a significant change when predicting H+7.

![Actual vs Predicted](./reports/figures/model_final_actual_vs_predicted_h+7_DKI_1.png)

Overall, this decline is evident in the consistent increase of RMSE and MAE values from H+1 to H+7. The increase in error as the time horizon extends can be explained by several perspectives, one of which is the basic principle of autocorrelation in time series data (error increases as the time horizon gets further).

## 5. Conclusion
The application of the XGBoost algorithm successfully predicted PM10 ISPU values for models H+1 through H+7. The model utilizes a sliding window technique with a 30-day lag as input and employs a Direct Strategy for prediction. The optimized XGBoost model demonstrates good generalization performance with an average RMSE of 12.48 and MAE of 10.01 on the Test data.
The highest prediction accuracy was achieved on the first day horizon (H+1**) with an RMSE of 10.99 and MAE of 8.64. However, model performance tends to decline as the prediction horizon increases. This suggests that XGBoost is highly effective for short term predictions, but uncertainty increases for longer-term forecasting.

## 📂 Project Structure
```text
.
├── data/               # Raw and processed datasets
├── models/             # Saved .pkl models (Baseline & Final)
├── notebooks/          # Main Jupyter Notebook
├── reports/figures/    # Visualization outputs
├── README.md           # Project documentation
├── requirements.txt    # Library dependencies
└── LICENSE             # MIT License