# NYC taxi demand forecasting

**How many pickups should dispatchers expect in the next hour?** We compared XGBoost, Prophet and a weekly baseline on 39.4 million cleaned yellow taxi trips from 2024. The dashboard shows how forecast errors vary across the city and five busy pickup zones.

[Read the slides](reports/presentation/nyc_taxi_forecasting_slides.pdf) · [PowerPoint](reports/presentation/nyc_taxi_forecasting_slides.pptx) · [Analysis notebook](notebooks/full_analysis_and_story.ipynb) · [All scores](models/metrics_overall.csv)

![Actual and predicted taxi pickups during the Thanksgiving demand change](reports/figures/presentation/pres_s5_climax_thanksgiving.png)

## Results for New York City

The test set covers 1,464 hours in November and December. Mean absolute error measures the average number of pickups by which each prediction missed the observed count.

| Forecast | Mean absolute error | Root mean squared error |
| --- | ---: | ---: |
| XGBoost, one hour ahead | **319.54** | **462.65** |
| XGBoost, one day ahead | 589.06 | 867.55 |
| Same hour last week | 932.47 | 1,490.16 |
| Prophet | 1,183.08 | 1,480.94 |

The one-hour model can use more recent observations. For next-day staffing, compare the 24-hour forecast with the weekly baseline. See [scores by time window](models/metrics_sliced.csv) and [SHAP feature contributions](reports/figures/shap_beeswarm_citywide.png).

## Explore the dashboard

Saved predictions, hourly features and SHAP values are included. From the repository root, run the following commands and open [localhost:8050](http://127.0.0.1:8050).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
python app/dashboard.py
```

Select the citywide series and November 26–29 to see the Thanksgiving change. Pick an hour to inspect the factors behind an individual forecast.

## Rebuild the analysis

Use Python 3.14 for the full environment in `requirements.txt`. Stage 1 downloads monthly NYC TLC trip files and Open-Meteo weather. Allow space for more than 650 MB of raw data. Later stages recreate the aggregate tables, fit the models and export charts.

```sh
python -m pip install -r requirements.txt
python src/01_download_clean.py --year 2024
python src/02_eda_bokeh.py
python src/03_features.py
python src/04_train_models.py
python src/05_evaluate_shap.py
python src/06_export_presentation_charts.py
```

**Team** · Hamzaoui Hanafi Abderraouf, Choutri Maamoune and Bendahmouche Abderraouf  
Data Visualization · Ferhat Abbas University Sétif 1
