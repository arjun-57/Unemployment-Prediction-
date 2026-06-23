"""
# Major Events Affecting Unemployment Rates by Country/Region (1991-2021)

This document compiles key events from 1991 to 2021 that could have influenced unemployment rates in each listed country or aggregate region. Events include economic crises, natural disasters, pandemics/epidemics, major labor strikes/protests, wars/conflicts, and significant policy reforms or shocks. Selection focuses on the most impactful "main ones" based on scale, duration, and economic/labor market effects (e.g., job losses, sector disruptions, migration). Data draws from historical records, with emphasis on those linked to employment volatility.

Entries are organized alphabetically for ease of reference. For aggregate regions (e.g., "Africa Eastern and Southern"), events represent shared or widespread shocks across the group. Where data is sparse, regional patterns are noted.

## Africa Eastern and Southern
- **1991-1994: End of Apartheid and Political Transition in South Africa** – Political reforms led to economic uncertainty, strikes, and initial job losses in mining/agriculture; unemployment spiked to 20-30% by mid-1990s due to restructuring.
- **1997-1998: El Niño Droughts** – Severe agricultural losses across region (e.g., Zimbabwe, Malawi); affected 20M+ people, causing rural unemployment surges via crop failures.
- **2000-2008: Zimbabwe Hyperinflation and Land Reforms** – Economic collapse (inflation >89 sextillion%); farm seizures displaced 4M workers, unemployment hit 80%.
- **2008 Global Financial Crisis** – Commodity price crash hit exports (e.g., Botswana diamonds, Zambia copper); regional unemployment rose 2-5%.
- **2014-2016: Cyclones and Floods (e.g., Idai in 2019 precursor events)** – Displaced millions in Mozambique/Malawi; infrastructure damage led to construction/mining job losses.
- **2014 Ebola Outbreak (spillover effects)** – Border closures in affected areas like DRC; tourism/agriculture hit, adding 1-2% to unemployment.
- **2015-2021: Ongoing Conflicts (e.g., Mozambique insurgency, South Sudan spillover)** – Displaced 2M+; economic shocks via aid dependency and oil disruptions.
- **2020 COVID-19 Pandemic** – Lockdowns caused 10-20% unemployment spikes; informal sector (70% of jobs) hardest hit.

## Africa Western and Central
- **1991-2003: Sierra Leone Civil War** – Destroyed mining/agriculture; post-war unemployment >50% due to infrastructure loss.
- **1994-1996: Liberian Civil War Spillover** – Regional refugee crisis; trade disruptions raised unemployment in Côte d'Ivoire/Guinea by 5-10%.
- **1997-1998: Oil Price Crash** – Hit Nigeria/Angola exports; unemployment in oil-dependent sectors rose 15%.
- **2008 Global Financial Crisis** – Food/fuel price spikes; rural-urban migration increased urban unemployment to 10-15%.
- **2014-2016: Ebola Epidemic** – Epicenter in Guinea/Liberia/Sierra Leone; healthcare/tourism collapse, unemployment surged 20-30%.
- **2015-2021: Boko Haram Insurgency (Nigeria/Cameroon/Chad)** – Displaced 2M+; agricultural disruptions led to food insecurity and job losses.
- **2019-2021: COVID-19 and Debt Crises** – Lockdowns + debt defaults (e.g., Zambia spillover); informal jobs (80%) evaporated, unemployment +10%.

## Afghanistan
- **1991-1996: Civil War Post-Soviet Withdrawal** – Factional fighting destroyed infrastructure; unemployment >60% in urban areas.
- **1996-2001: Taliban Rule** – Opium bans disrupted rural economy; forced labor policies spiked underemployment.
- **2001-2021: US-Led War and Insurgency** – Ongoing conflict displaced 6M+; reconstruction booms offset by security-driven job instability.
- **2014-2015: Opium Production Fluctuations** – Bans/culls affected 300K farm jobs; unemployment in agriculture rose 20%.
- **2020 COVID-19** – Aid cuts + lockdowns; unemployment hit 25%.

... (document truncated here for brevity in module docstring; full document available via HISTORICAL_EVENTS_DOC variable)
"""

import pandas as pd
import numpy as np
import warnings
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import os

# Path (relative to this file) where the full historical events document is stored.
HISTORICAL_EVENTS_FILE = os.path.join(os.path.dirname(__file__), 'data', 'historical_events.md')

# Fallback text used only if the data file is missing or unreadable.
HISTORICAL_EVENTS_DOC = "Major events document not available in file; please check HISTORICAL_EVENTS_FILE path."

def get_historical_events_document():
    """Return the historical-events document.

    Priority: read from HISTORICAL_EVENTS_FILE if present; otherwise return the in-code fallback string.
    """
    try:
        if os.path.exists(HISTORICAL_EVENTS_FILE):
            with open(HISTORICAL_EVENTS_FILE, 'r', encoding='utf-8') as fh:
                return fh.read()
    except Exception:
        # fall through to return fallback text
        pass
    return HISTORICAL_EVENTS_DOC

# (get_historical_events_document is defined above and reads the file if present)


def load_data(path):
    """Load and preprocess the unemployment dataset."""
    df = pd.read_csv(path)
    return df

def discretize_unemployment(rates, percentile_bins=True):
    """Convert continuous unemployment rates to low/medium/high classes.
    
    Args:
        rates: Array-like of unemployment rates
        percentile_bins: If True, use 33rd/66th percentiles; if False use fixed bins
    Returns:
        Array of class labels: 0 (low), 1 (medium), 2 (high)
    """
    rates = np.array(rates)
    valid_rates = rates[~np.isnan(rates)]
    
    if len(valid_rates) == 0:
        return np.zeros(len(rates))  # Default to low if no valid data
        
    if percentile_bins:
        # Ensure at least some data in each class by adjusting percentiles
        boundaries = np.percentile(valid_rates, [25, 75])  # wider bands
    else:
        # Use data-driven fixed boundaries
        mean_rate = np.mean(valid_rates)
        std_rate = np.std(valid_rates)
        boundaries = [mean_rate - 0.5*std_rate, mean_rate + 0.5*std_rate]
    
    labels = np.zeros(len(rates))
    labels[rates > boundaries[0]] = 1
    labels[rates > boundaries[1]] = 2
    return labels

def get_model_metrics(y_true, y_pred):
    """Compute classification metrics."""
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'report': classification_report(y_true, y_pred, 
                                     output_dict=True,
                                     zero_division=0)  # Handle class imbalance gracefully
    }
    return metrics

def get_event_features(country):
    """Extract events for a specific country from the historical events document."""
    years = list(range(1991, 2022))
    event_data = []
    
    # Try to get country-specific events from the document
    doc = get_historical_events_document()
    country_pattern = f"## {country}\\n([^#]*?)(?=\\n##|$)"
    import re
    country_match = re.search(country_pattern, doc, re.DOTALL)
    country_events = {}
    
    if country_match:
        events_text = country_match.group(1)
        # Extract year-based events
        event_pattern = r"\*\*(\d{4}(?:-\d{4})?):([^*]+?)\*\*([^*]+?)(?=\n\-|\n\n|$)"
        events = re.finditer(event_pattern, events_text)
        for event in events:
            year_range, title, description = event.groups()
            if '-' in year_range:
                start_year, end_year = map(int, year_range.split('-'))
            else:
                start_year = end_year = int(year_range)
            
            event_text = f"{title.strip()}: {description.strip()}"
            for year in range(start_year, end_year + 1):
                if year not in country_events:
                    country_events[year] = []
                country_events[year].append(event_text)
    
    # Build the event data structure
    for year in years:
        events = country_events.get(year, [])
        impact = len(events) / 3 if events else 0  # Scale impact by number of events
        event_data.append({
            "year": year,
            "impact": min(impact, 1.0),  # Cap impact at 1.0
            "events": events
        })
    
    return event_data

def predict_synthetic(country):
    """Generate synthetic predictions (continuous values, not classification)."""
    years = list(range(2022, 2042))
    base_rate = 7.0
    predictions = []
    seed = int(hash(country + 'synthetic') & 0xffffffff)
    rng = np.random.RandomState(seed)
    for year in years:
        fluctuation = rng.uniform(-1, 1)
        rate = max(base_rate + fluctuation, 0)
        predictions.append({
            "year": year, 
            "predicted_unemployment": round(rate, 2),
            "predicted_class": None  # Synthetic model doesn't do classification
        })
    return {"model": "synthetic", "predictions": predictions}

def prepare_data(country, unemployment_df, discretize=True):
    """Prepare training data for a country."""
    data = unemployment_df[unemployment_df['Country Name'] == country]
    if data.empty:
        return None, None, None, None
    
    years = pd.Series(range(1991, 2022))
    values = data.iloc[0][[str(y) for y in range(1991, 2022)]].astype(float).to_numpy()
    
    # Handle missing or invalid values
    mask = ~np.isnan(values)
    if not np.any(mask):
        return None, None, None, None
    
    # Filter out NaN values
    valid_years = years[mask]
    valid_values = values[mask]
    
    if len(valid_values) < 10:  # Need enough data points
        return None, None, None, None
    
    # Use 80% for training, 20% for testing
    split_idx = int(len(valid_years) * 0.8)
    X_train = valid_years[:split_idx].to_numpy().reshape(-1, 1)
    X_test = valid_years[split_idx:].to_numpy().reshape(-1, 1)
    y_train = valid_values[:split_idx]
    y_test = valid_values[split_idx:]
    
    if discretize:
        # Convert to classes using training data percentiles
        y_train = discretize_unemployment(y_train, percentile_bins=True)
        y_test = discretize_unemployment(y_test, percentile_bins=True)
    
    return X_train, X_test, y_train, y_test

def get_class_bounds(train_data):
    """Get boundaries for unemployment rate classes."""
    low_bound = np.percentile(train_data, 33)
    high_bound = np.percentile(train_data, 66)
    return low_bound, high_bound

def class_to_rate(pred_class, bounds):
    """Convert class prediction to approximate unemployment rate."""
    low_bound, high_bound = bounds
    if pred_class == 0:
        return (0 + low_bound) / 2
    elif pred_class == 1:
        return (low_bound + high_bound) / 2
    else:
        return (high_bound + 30) / 2  # Assuming max rate around 30%

def predict_svm(country, unemployment_df):
    """Predict unemployment classes using SVM."""
    X_train, X_test, y_train, y_test = prepare_data(country, unemployment_df)
    if X_train is None:
        return {"model": "svm", "predictions": [], "metrics": {}}
        
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Get class boundaries from training data
    bounds = get_class_bounds(y_train)
    
    model = SVC(kernel='rbf', random_state=42, probability=True)
    model.fit(X_train_scaled, discretize_unemployment(y_train))
    
    # Predict test set for metrics
    test_pred = model.predict(X_test_scaled)
    metrics = get_model_metrics(discretize_unemployment(y_test), test_pred)
    
    # Predict future
    future_years = np.array(range(2022, 2042)).reshape(-1, 1)
    future_scaled = scaler.transform(future_years)
    future_pred = model.predict(future_scaled)
    future_proba = model.predict_proba(future_scaled)
    
    predictions = []
    for year, pred, proba in zip(range(2022, 2042), future_pred, future_proba):
        rate = class_to_rate(pred, bounds)
        predictions.append({
            "year": year,
            "predicted_class": int(pred),
            "predicted_unemployment": round(float(rate), 2),
            "confidence": round(float(max(proba)) * 100, 1)
        })
    
    return {"model": "svm", "predictions": predictions, "metrics": metrics}

def predict_logistic(country, unemployment_df):
    """Predict unemployment classes using logistic regression."""
    X_train, X_test, y_train, y_test = prepare_data(country, unemployment_df)
    if X_train is None:
        return {"model": "logistic", "predictions": [], "metrics": {}}
        
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Get class boundaries from training data
    bounds = get_class_bounds(y_train)
    
    model = LogisticRegression(random_state=42, multi_class='multinomial')
    model.fit(X_train_scaled, discretize_unemployment(y_train))
    
    # Predict test set for metrics
    test_pred = model.predict(X_test_scaled)
    metrics = get_model_metrics(discretize_unemployment(y_test), test_pred)
    
    # Predict future
    future_years = np.array(range(2022, 2042)).reshape(-1, 1)
    future_scaled = scaler.transform(future_years)
    future_pred = model.predict(future_scaled)
    future_proba = model.predict_proba(future_scaled)
    
    predictions = []
    for year, pred, proba in zip(range(2022, 2042), future_pred, future_proba):
        rate = class_to_rate(pred, bounds)
        predictions.append({
            "year": year,
            "predicted_class": int(pred),
            "predicted_unemployment": round(float(rate), 2),
            "confidence": round(float(max(proba)) * 100, 1)
        })
    
    return {"model": "logistic", "predictions": predictions, "metrics": metrics}

def predict_random_forest(country, unemployment_df):
    """Predict unemployment classes using random forest."""
    X_train, X_test, y_train, y_test = prepare_data(country, unemployment_df)
    if X_train is None:
        return {"model": "randomforest", "predictions": [], "metrics": {}}
    
    # Get class boundaries from training data
    bounds = get_class_bounds(y_train)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, discretize_unemployment(y_train))
    
    # Predict test set for metrics
    test_pred = model.predict(X_test)
    metrics = get_model_metrics(discretize_unemployment(y_test), test_pred)
    
    # Predict future
    future_years = np.array(range(2022, 2042)).reshape(-1, 1)
    future_pred = model.predict(future_years)
    future_proba = model.predict_proba(future_years)
    
    predictions = []
    for year, pred, proba in zip(range(2022, 2042), future_pred, future_proba):
        rate = class_to_rate(pred, bounds)
        predictions.append({
            "year": year,
            "predicted_class": int(pred),
            "predicted_unemployment": round(float(rate), 2),
            "confidence": round(float(max(proba)) * 100, 1)
        })
    
    return {"model": "randomforest", "predictions": predictions, "metrics": metrics}

def predict(country, unemployment_df):
    """Run all models and return combined predictions with metrics."""
    # Get predictions from all models
    synthetic = predict_synthetic(country)  # Already in correct format
    svm = predict_svm(country, unemployment_df)
    logistic = predict_logistic(country, unemployment_df)
    rf = predict_random_forest(country, unemployment_df)
    
    # Return all models' results
    return {
        "models": [synthetic, svm, logistic, rf],
        "class_mapping": {
            0: "Low",
            1: "Medium", 
            2: "High"
        }
    }
