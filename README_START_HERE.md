# Caraga HeatWatch — automated 5-day RF + XGBoost predictions

This repository includes a seven-location five-day heat-index research dashboard, a Python **Random Forest** / **XGBoost** training and inference pipeline, and a twice-daily GitHub Actions workflow.

## Model identity and scientific limitations

**These are NEW research-adaptation models**, not the trained RF/XGBoost V2 artifacts from the original RSTF study. The original 2023–2026 study evaluation and its MAE/RMSE/R² scores do **not** establish accuracy for these models. The archive remains available unchanged in the dashboard. Outputs are experimental and must never substitute for official PAGASA advisories.

Training inputs: Open-Meteo historical ERA5 air temperature and humidity (2010–2020); NOAA/NWS-derived heat index targets. Inference inputs: recent hourly weather fields provided by Open-Meteo; **not** independent NOAA ground-station observations. Thirty-six origin-only predictors are used, and both models generate 120 hourly direct forecasts for each of seven locations (840 rows total). No synthetic records are published.

## Run the forecasting workflow

Open [Actions](https://github.com/christiancabag2008-arch/caraga-heatwatch/actions) and choose **Update live RF and XGBoost forecasts**. If the push trigger did not start the initial job, click **Run workflow**.

The workflow trains RF and XGBoost on the first successful run, then commits `models/*.joblib`, `models/training_info.json`, and `site/model_forecasts/latest.json`. It is scheduled at **06:17 and 18:17 Philippine time**, though GitHub schedule execution is not guaranteed to occur exactly on time. If a job fails, check its logs and make sure **Settings → Actions → General → Workflow permissions** allows read and write, or the job will not be able to publish its output.

The initial model training requires several external Open-Meteo calls and may fail due to rate limits, unavailable data, job timeouts, or GitHub Actions permissions. It has **not** yet been tested end-to-end with live ERA5 inputs.

To test the model pipeline without networking or creating real published predictions:

```bash
pip install -r requirements.txt
python pipeline/generate_forecasts.py --offline-test
```

## Publish the website to the EXISTING Netlify project

Connect the GitHub repository to the existing [caraga-heatwatch.netlify.app](https://caraga-heatwatch.netlify.app) project through Netlify's deployment settings. Keep the existing Netlify project so its URL/QR code stay unchanged. Set the publish directory to **site** (already declared in `netlify.toml`). Netlify must redeploy after the GitHub Actions commit; the Python script does not run inside Netlify.

After a successful pipeline job and Netlify deploy, visit:

- `https://caraga-heatwatch.netlify.app/model_forecasts/latest.json` — should show `"status":"ok"`, a recent `issue_datetime_pht`, and 840 model prediction rows.
- `https://caraga-heatwatch.netlify.app` — select **Current RF + XGBoost** for the fresh model graphs.

An old timestamp, `"status":"not_generated"`, or a fetch error means the pipeline or deployment has not completed. Do not mistake the separate weather-provider outlook for RF/XGBoost predictions.

## Source files

- `pipeline/generate_forecasts.py`: training and inference.
- `site/index.html`: current model graphs and preserved research dashboard.
- `.github/workflows/forecast.yml`: scheduled automated training/refresh.
- `site/model_forecasts/latest.json`: placeholder until the first successful real forecasting run.
- `netlify.toml`: deployment configuration.

This website remains an academic research prototype.
