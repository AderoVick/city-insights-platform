# City Insights Platform

[Explore the interactive dashboard](https://aderovick.github.io/city-insights-platform/) · [Forecast results](web/holdout.csv) · [Hourly observations](data/raw/city_timeseries.csv) · [Victor Odhiambo Adero](https://aderovick.github.io/portfolio/)

How much does an hour of traffic, weather and air quality data tell us about the next hour? This reproducible example covers 1,344 **synthetic** hourly observations from Nairobi, Mombasa, Kisumu and Eldoret, 1–14 January 2025. It is a simulation for testing methods. Do not use these readings for public health decisions.

## What the model adds

| One-hour forecast | Mean absolute error (µg/m³) |
| --- | ---: |
| Use the current PM₂.₅ reading | 6.876 |
| Random forest | 5.095 |

The forest reduced mean absolute error by **25.9%** on these 288 test hours across four cities. The interactive page compares both methods by city and lets you export any view. Reproduce the numbers from the saved results by taking the mean of the absolute differences between `actual` and each prediction column. The saved output used scikit-learn 1.10.0. Library versions can affect retraining.

We train once on 1,044 examples whose targets precede 12 January. At each subsequent hour the model sees the latest observed values. It predicts one hour ahead, for 72 target hours in each city. The input features include current weather, traffic and PM₂.₅, recent lags and a rush-hour flag. Missing hours invalidate windows that cross the gap. The forest uses 120 trees, a minimum leaf size of three and seed 42. A longer, independently measured series would be needed to evaluate seasonal and real-world performance.

## Run it locally

Use Python 3.12 and a fresh virtual environment from the repository root.

```sh
python -m venv .venv
# Activate with source .venv/bin/activate on macOS or Linux
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m src.models.train_model
python -m streamlit run src/dashboard/app.py
```

Training validates the CSV, builds lagged features, writes processed tables, regenerates `web/holdout.csv` and saves a local model under `models/`. The Streamlit app fits directly from the bundled data and includes an interactive next-hour scenario. To run the separate static demo locally, use `python -m http.server 8080 --bind 127.0.0.1` from a clean checkout, then open [localhost](http://127.0.0.1:8080/). The static demo reads the checked-in CSVs. It needs no remote model server.

## API

After training, start `python -m uvicorn src.api.app:app`. See [API docs](http://127.0.0.1:8000/docs) and [model health](http://127.0.0.1:8000/health). Example request to `POST /predict` for a single city with consecutive hourly readings

```json
{"traffic_flow":219,"avg_speed_kmh":45,"temp_c":19.3,"humidity":61,"rain_mm":0.9,"pm25":10.9,"pm25_lag1":12.6,"pm25_lag2":10.6,"flow_lag1":209,"speed_lag1":43,"is_rush":0}
```

The response includes the prediction and persistence benchmark. Invalid observations return 422. If the model is missing or incompatible the API returns 503. Load only locally trained model files.

## Other entry points

- Build the API image with `docker build -t city-insights .` and run `docker run --rm -p 8000:8000 city-insights`.
- For the optional exploration notebook, add `python -m pip install jupyterlab matplotlib` and open [01_eda.ipynb](notebooks/01_eda.ipynb).
- The [MIT licence](LICENSE) includes the original copyright notice.
