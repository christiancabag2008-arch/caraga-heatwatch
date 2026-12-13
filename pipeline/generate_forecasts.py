#!/usr/bin/env python3
"""Caraga HeatWatch: seven-location direct 120-hour Random Forest/XGBoost forecasts.

Newly trained research-adaptation models. NOT the original evaluated V2 artifacts.

Training: Open-Meteo ERA5 hourly 2010-2020, 14-day forecast origins, 36 origin-only
features. Inference: recent Open-Meteo forecast-API past model weather values, NOT
independent NOAA observations. Never include future weather observations in inputs.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

PHT = ZoneInfo('Asia/Manila')
ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / 'site' / 'model_forecasts' / 'latest.json'
MODELS = ROOT / 'models'
LOCATIONS = {
    'butuan_city': ('Butuan City', 8.95, 125.54),
    'cabadbaran_city': ('Cabadbaran City', 9.12, 125.53),
    'bayugan_city': ('Bayugan City', 8.71, 125.75),
    'surigao_city': ('Surigao City', 9.79, 125.50),
    'tandag_city': ('Tandag City', 9.08, 126.20),
    'bislig_city': ('Bislig City', 8.21, 126.32),
    'san_jose_dinagat_islands': ('San Jose, Dinagat Islands', 10.00, 125.57),
}
LAGS = (0, 1, 3, 6, 12, 24, 48, 72, 168)
SERIES = ('temperature_2m', 'relative_humidity_2m', 'heat_index')
FEATURES = [f'{s}_lag_{h}' for s in SERIES for h in LAGS] + [
    'latitude', 'longitude', 'issue_hour', 'issue_month', 'issue_dayofyear',
    'lead_hours', 'target_hour', 'target_month', 'target_dayofyear'
]
assert len(FEATURES) == 36
SESSION = requests.Session()
SESSION.headers['User-Agent'] = 'CaragaHeatWatch-student-research/1.0 (noncommercial education)'


def noaa_heat_index_c(temperature_c, rh_percent):
    """NWS conditional heat-index algorithm, Celsius output; vectorized."""
    temp = np.asarray(temperature_c, dtype=float)
    rh = np.asarray(rh_percent, dtype=float)
    t = temp * 1.8 + 32
    simple = .5 * (t + 61 + (t - 68) * 1.2 + rh * .094)
    full = (
        -42.379 + 2.04901523*t + 10.14333127*rh - .22475541*t*rh
        - .00683783*t*t - .05481717*rh*rh + .00122874*t*t*rh
        + .00085282*t*rh*rh - .00000199*t*t*rh*rh
    )
    low = (rh < 13) & (t >= 80) & (t <= 112)
    high = (rh > 85) & (t >= 80) & (t <= 87)
    full = np.where(low, full - ((13-rh)/4) * np.sqrt(np.maximum(0,(17-np.abs(t-95))/17)), full)
    full = np.where(high, full + ((rh-85)/10) * ((87-t)/5), full)
    f = np.where((simple+t)/2 >= 80, full, simple)
    return (f-32)*5/9


def request_json(url: str, params: dict, attempts: int = 5):
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, params=params, timeout=(15, 110))
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f'HTTP {response.status_code}', response=response)
            response.raise_for_status()
            body = response.json()
            if isinstance(body, dict) and body.get('error'):
                raise ValueError(body.get('reason', 'Weather provider error'))
            return body
        except (requests.RequestException, ValueError) as exc:
            if attempt == attempts-1:
                raise RuntimeError(f'Open-Meteo request failed after {attempts} tries: {exc}') from exc
            delay = min(45, 3*(2**attempt))
            print(f'Provider request failed: {exc}. Retrying after {delay}s.', flush=True)
            time.sleep(delay)
    raise AssertionError('unreachable')


def decode_locations(payload):
    if isinstance(payload, dict):
        payload = [payload]
    if not isinstance(payload, list) or len(payload) != len(LOCATIONS):
        raise ValueError(f'Expected data for {len(LOCATIONS)} locations, received {len(payload) if isinstance(payload,list) else type(payload).__name__}')
    out = {}
    for slug, point in zip(LOCATIONS, payload):
        hourly = point.get('hourly') if isinstance(point, dict) else None
        if not hourly:
            raise ValueError(f'Missing hourly data for {slug}')
        ts = hourly.get('time', [])
        temp = hourly.get('temperature_2m', [])
        rh = hourly.get('relative_humidity_2m', [])
        if not (len(ts) == len(temp) == len(rh)):
            raise ValueError(f'Hourly series lengths mismatch for {slug}')
        df = pd.DataFrame({'time':pd.to_datetime(ts), 'temperature_2m':pd.to_numeric(temp, errors='coerce'),
                           'relative_humidity_2m':pd.to_numeric(rh, errors='coerce')})
        if df.time.duplicated().any():
            raise ValueError(f'Duplicate hourly timestamps for {slug}')
        df = df.set_index('time').sort_index()
        df['heat_index'] = noaa_heat_index_c(df.temperature_2m.values, df.relative_humidity_2m.values)
        out[slug] = df
    return out


def params_for_sites():
    return {
        'latitude': ','.join(str(x[1]) for x in LOCATIONS.values()),
        'longitude': ','.join(str(x[2]) for x in LOCATIONS.values()),
        'hourly': 'temperature_2m,relative_humidity_2m',
        'timezone': 'Asia/Manila', 'temperature_unit': 'celsius'
    }


def fetch_era5_training():
    print('Retrieving historical ERA5 2010–2020 across seven coordinates...', flush=True)
    chunks = {k: [] for k in LOCATIONS}
    for start_year in range(2010, 2021, 2):
        end_year = min(2020, start_year+1)
        args = {**params_for_sites(), 'models':'era5', 'start_date':f'{start_year}-01-01', 'end_date':f'{end_year}-12-31'}
        response = request_json('https://archive-api.open-meteo.com/v1/archive', args)
        frames = decode_locations(response)
        for slug, df in frames.items():
            chunks[slug].append(df)
        print(f'  Fetched {start_year}–{end_year}', flush=True)
        time.sleep(1)  # Be considerate of public service.
    result = {}
    for slug, pieces in chunks.items():
        merged = pd.concat(pieces).sort_index()
        if merged.index.duplicated().any():
            raise ValueError('Duplicated timestamp in historical data for '+slug)
        merged = merged.asfreq('h')  # Missing hours remain NaN, never fabricated.
        result[slug] = merged
        print('  %s historical hours %s–%s: %s' %(slug,merged.index.min(),merged.index.max(),len(merged)), flush=True)
    return result


def issue_predictors(df: pd.DataFrame, slug: str, issue: pd.Timestamp, leads: np.ndarray):
    """Return feature matrix (len(leads),36) built solely from origin-available rows."""
    name, lat, lon = LOCATIONS[slug]
    if not all(issue - pd.Timedelta(hours=h) in df.index for h in LAGS):
        raise ValueError(f'History shorter than 168 hours for {slug} at {issue}')
    past = [df.at[issue - pd.Timedelta(hours=h), col] for col in SERIES for h in LAGS]
    if not np.isfinite(past).all():
        raise ValueError(f'Missing/invalid historical input for {slug} at {issue}')
    target = pd.DatetimeIndex([issue + pd.Timedelta(hours=int(h)) for h in leads])
    n = len(leads)
    static = np.array(past+[lat, lon, issue.hour, issue.month, issue.dayofyear],dtype=float)
    arr = np.empty((n,36),dtype=np.float64)
    arr[:,:32] = static
    arr[:,32] = leads
    arr[:,33] = target.hour
    arr[:,34] = target.month
    arr[:,35] = target.dayofyear
    return arr, target


def build_training_examples(frames):
    print('Constructing origin-only 36-feature, 120-hour supervised examples...', flush=True)
    matrices, labels = [], []
    leads = np.arange(1,121)
    end = pd.Timestamp('2020-12-31 23:00')
    origin_list = pd.date_range('2010-01-08 00:00', end-pd.Timedelta(hours=120), freq='14D')
    for slug,df in frames.items():
        count=0
        for issue in origin_list:
            try:
                x, targets = issue_predictors(df, slug, issue, leads)
            except ValueError:
                continue
            y = df['heat_index'].reindex(targets).to_numpy(dtype=float)
            keep = np.isfinite(y)
            # Only complete five-day issuance windows, like the research protocol.
            if not keep.all():
                continue
            matrices.append(x.astype('float32'))
            labels.append(y.astype('float32'))
            count += 1
        print(f'  {slug}: {count} complete training origins',flush=True)
    if not matrices:
        raise RuntimeError('No complete training examples from ERA5 archive')
    X = np.concatenate(matrices,axis=0)
    y = np.concatenate(labels,axis=0)
    print(f'Training pairs: {len(y)} / predictors: {X.shape[1]}',flush=True)
    return X,y


def make_models(small=False):
    rf = RandomForestRegressor(n_estimators=12 if small else 80,max_depth=8 if small else 14,
                               min_samples_leaf=5,max_features=.8,random_state=42,n_jobs=4)
    xgb = XGBRegressor(n_estimators=24 if small else 250,max_depth=4 if small else 6,
                       learning_rate=.05,subsample=.8,colsample_bytree=.8,
                       objective='reg:squarederror',tree_method='hist',random_state=42,n_jobs=4)
    return rf,xgb


def train(frames=None, small=False):
    if frames is None:
        frames = fetch_era5_training()
    X,y = build_training_examples(frames)
    rf,xgb = make_models(small=small)
    print('Training Random Forest...', flush=True)
    rf.fit(X,y)
    print('Training XGBoost...', flush=True)
    xgb.fit(X,y)
    MODELS.mkdir(exist_ok=True,parents=True)
    joblib.dump(rf, MODELS/'random_forest.joblib', compress=3)
    joblib.dump(xgb, MODELS/'xgboost.joblib', compress=3)
    info = {
        'model_identity':'New 7-location research-adaptation models (NOT original RSTF V2 saved models)',
        'training_weather':'Open-Meteo ERA5 reconstruction, not independent station observations',
        'training_period':'2010-01-01 to 2020-12-31',
        'training_records':int(len(y)), 'features': FEATURES,
        'origin_step_days':14, 'forecast_leads':120,
        'rf_configuration':rf.get_params(),'xgb_configuration':{
            'n_estimators':xgb.n_estimators,'max_depth':xgb.max_depth,'learning_rate':xgb.learning_rate,
            'subsample':xgb.subsample,'colsample_bytree':xgb.colsample_bytree},
        'trained_utc':datetime.now(timezone.utc).isoformat(),
        'historical_evaluation':'Not independently validated here; original study metrics do not apply',
    }
    (MODELS/'training_info.json').write_text(json.dumps(info,indent=2,default=str),encoding='utf-8')
    print('Trained and saved new models.',flush=True)
    return rf,xgb,info


def fetch_recent_inputs():
    params={**params_for_sites(),'past_days':9,'forecast_days':1}
    return decode_locations(request_json('https://api.open-meteo.com/v1/forecast',params))


def forecast(frames,rf,xgb,training_info,at=None):
    if at is None:
        at = datetime.now(PHT) - timedelta(hours=2)
    if at.tzinfo is None:
        at=at.replace(tzinfo=PHT)
    newest = pd.Timestamp(at.astimezone(PHT).replace(minute=0,second=0,microsecond=0,tzinfo=None))
    # Prefer a recent common issuance with complete input history at all sites.
    # Provider latency varies, so step backward at most 8 hours; never fabricate rows.
    issue = None
    for offset in range(9):
        candidate = newest - pd.Timedelta(hours=offset)
        try:
            for city, history in frames.items():
                issue_predictors(history, city, candidate, np.array([1]))
        except (KeyError, ValueError):
            continue
        issue = candidate
        break
    if issue is None:
        raise ValueError('No complete recent 168-hour weather history for a shared seven-location forecast origin')
    leads=np.arange(1,121)
    rows=[]
    for slug,frame in frames.items():
        X,targets=issue_predictors(frame,slug,issue,leads)
        pred_rf=rf.predict(X.astype('float32'))
        pred_xgb=xgb.predict(X.astype('float32'))
        if not np.isfinite(pred_rf).all() or not np.isfinite(pred_xgb).all():
            raise ValueError('Model generated non-finite heat index output for '+slug)
        for target,lead,v1,v2 in zip(targets,leads,pred_rf,pred_xgb):
            rows.append([slug,target.strftime('%Y-%m-%d %H:%M:%S'),int(lead),round(float(v1),4),round(float(v2),4)])
    if len(rows)!=840:raise AssertionError('Expected 7 * 120 = 840 predictions')
    payload={
        'status':'ok', 'generated_at_utc':datetime.now(timezone.utc).isoformat(),
        'issue_datetime_pht':issue.strftime('%Y-%m-%d %H:%M:%S'),
        'input_last_hour_pht':issue.strftime('%Y-%m-%d %H:%M:%S'),
        'input_source':'Open-Meteo forecast API recent modeled/hindcast weather; not NOAA measurements',
        'model_identity':training_info['model_identity'],
        'training_period':training_info['training_period'],
        'training_records':training_info['training_records'],
        'validation_status':'Newly trained models are not covered by the archived RSTF test metrics',
        'locations':{s:list(v) for s,v in LOCATIONS.items()},
        'predictions':rows,
    }
    return payload


def save_payload(payload):
    SITE.parent.mkdir(parents=True, exist_ok=True)
    temporary = SITE.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload,separators=(',',':'),ensure_ascii=False),encoding='utf-8')
    temporary.replace(SITE)
    print(f'Wrote {len(payload["predictions"])} predictions to {SITE}',flush=True)



def save_daily_history(payload):
    """Preserve one actual model-forecast run per PHT calendar day, newest run wins.

    History is based on predictions issued at the time: never replace missing
    dates with reconstructed historical weather or make accuracy claims.
    """
    folder = SITE.parent
    archive = folder / 'archive'
    archive.mkdir(parents=True, exist_ok=True)
    history_path = folder / 'history.json'
    generated = datetime.fromisoformat(payload['generated_at_utc'].replace('Z', '+00:00'))
    date_pht = generated.astimezone(PHT).date()
    date_key = date_pht.isoformat()
    grouped = {slug: [] for slug in LOCATIONS}
    for record in payload['predictions']:
        slug, target, lead, rf_val, xgb_val = record
        if slug not in grouped:
            raise ValueError('Unexpected location in daily archive: ' + slug)
        grouped[slug].append(record)
    per_location = {}
    for slug, rows in grouped.items():
        if len(rows) != 120 or sorted(int(r[2]) for r in rows) != list(range(1, 121)):
            raise ValueError('Missing or duplicate forecast hours in archive for ' + slug)
        peaks = {}
        for hours in (24, 72, 120):
            subset = [r for r in rows if int(r[2]) <= hours]
            peaks[str(hours)] = {
                'rf_peak_c': round(max(float(r[3]) for r in subset), 2),
                'xgb_peak_c': round(max(float(r[4]) for r in subset), 2),
            }
        per_location[slug] = peaks
    entry = {
        'date_pht': date_key,
        'generated_at_utc': payload['generated_at_utc'],
        'issue_datetime_pht': payload['issue_datetime_pht'],
        'archive_file': f'archive/{date_key}.json',
        'model_identity': payload['model_identity'],
        'prediction_rows': len(payload['predictions']),
        'locations': per_location,
    }
    if history_path.exists():
        existing = json.loads(history_path.read_text(encoding='utf-8'))
        if existing.get('schema_version') != 1:
            raise ValueError('Unrecognized daily history schema')
        entries = {row['date_pht']: row for row in existing.get('days', [])}
    else:
        entries = {}
    previous = entries.get(date_key)
    if previous and previous.get('generated_at_utc', '') > payload['generated_at_utc']:
        raise ValueError('Refusing to replace a newer archived forecast with an older run')
    entries[date_key] = entry
    cutoff = (date_pht - timedelta(days=29)).isoformat()
    entries = {day: value for day, value in entries.items() if cutoff <= day <= date_key}

    # Full original model outputs are archived as well as the compact 30-day summary.
    full_path = archive / f'{date_key}.json'
    temporary = full_path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, separators=(',', ':'), ensure_ascii=False), encoding='utf-8')
    temporary.replace(full_path)
    manifest = {
        'schema_version': 1,
        'timezone': 'Asia/Manila',
        'updated_at_utc': payload['generated_at_utc'],
        'history_basis': 'Actual automatically generated forecasts, grouped by local run date',
        'daily_peaks': 'Maximum predicted heat index for lead hours 1–24, 1–72, or 1–120, not observed weather',
        'max_days': 30,
        'days': sorted(entries.values(), key=lambda row: row['date_pht'], reverse=True),
    }
    temp_manifest = history_path.with_suffix('.tmp')
    temp_manifest.write_text(json.dumps(manifest, separators=(',', ':'), ensure_ascii=False), encoding='utf-8')
    temp_manifest.replace(history_path)

    # Retain only the rolling 30-day files to limit repository size.
    for old in archive.glob('????-??-??.json'):
        if old.stem < cutoff or old.stem > date_key:
            old.unlink()
    print(f'Archived {date_key} PHT with {len(per_location)} locations; retained {len(entries)} saved days.', flush=True)


def demo_data():
    """Synthetic offline test only; NEVER publish synthetic predictions as real weather."""
    rng = pd.date_range('2010-01-01','2010-04-20 23:00',freq='h')
    out={}
    for i,slug in enumerate(LOCATIONS):
        d=np.arange(len(rng)); T=29+4*np.sin(d*2*np.pi/24)+.3*i
        H=70-10*np.sin(d*2*np.pi/24)+.2*i
        frame=pd.DataFrame({'temperature_2m':T,'relative_humidity_2m':H},index=rng)
        frame['heat_index']=noaa_heat_index_c(T,H)
        out[slug]=frame
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--retrain',action='store_true',help='Discard existing trained models and retrain using ERA5 2010–2020')
    parser.add_argument('--offline-test',action='store_true',help='Generate only synthetic in-memory data, with no published files')
    args=parser.parse_args()
    if args.offline_test:
        frames=demo_data()
        X,y=build_training_examples(frames)
        rf,xgb=make_models(small=True)
        rf.fit(X,y);xgb.fit(X,y)
        # Preview must have 168 hours of history; use a date later than train samples.
        sample=forecast(frames,rf,xgb,{'model_identity':'OFFLINE TEST','training_period':'synthetic','training_records':len(y)},
                        at=datetime(2010,4,20,12,tzinfo=PHT))
        assert len(sample['predictions'])==840
        assert sample['predictions'][0][2]==1
        print('PASS: synthetic end-to-end test generated 840 entries. No files published.')
        return
    if args.retrain or not all((MODELS/x).exists() for x in ('random_forest.joblib','xgboost.joblib','training_info.json')):
        rf,xgb,info = train()
    else:
        rf=joblib.load(MODELS/'random_forest.joblib')
        xgb=joblib.load(MODELS/'xgboost.joblib')
        info=json.loads((MODELS/'training_info.json').read_text(encoding='utf-8'))
        if info.get('features')!=FEATURES:
            raise RuntimeError('Training feature order mismatch; retrain required')
    payload=forecast(fetch_recent_inputs(),rf,xgb,info)
    save_payload(payload)
    save_daily_history(payload)


if __name__=='__main__':
    main()