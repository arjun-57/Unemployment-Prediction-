from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import pandas as pd
import numpy as np
import model as mdl

app = Flask(__name__)
CORS(app)

csv_path = r'data/unemployment-analysis.csv'
unemployment_df = mdl.load_data(csv_path)

countries = unemployment_df['Country Name'].unique().tolist()

def get_country_data(country):
    df = unemployment_df[unemployment_df['Country Name'] == country]
    if df.empty:
        return None
    row = df.iloc[0]
    data = {year: row[str(year)] for year in range(1991, 2022) if str(year) in df.index or str(year) in df.index}
    # if row columns are strings, fallback to columns
    if not data:
        data = {year: row[str(year)] for year in range(1991, 2022) if str(year) in unemployment_df.columns}
    return data

def get_event_features(country):
    return mdl.get_event_features(country)

@app.route('/')
def home():
    return render_template('index.html', countries=countries)

@app.route('/api/countries')
def api_countries():
    return jsonify(countries)

@app.route('/api/data/<country>')
def api_data(country):
    data = get_country_data(country)
    if not data:
        return jsonify({'error': 'Country not found'}), 404
    return jsonify(data)

@app.route('/api/predict/<country>')
def api_predict(country):
    """Get predictions from all models for a country."""
    result = mdl.predict(country, unemployment_df)
    return jsonify(result)

@app.route('/api/events/<country>')
def api_events(country):
    events = get_event_features(country)
    # include the historical events document as context; frontend can display or use it
    try:
        doc = mdl.get_historical_events_document()
    except Exception:
        doc = None
    # include the file path for clarity
    doc_path = getattr(mdl, 'HISTORICAL_EVENTS_FILE', None)
    return jsonify({"events": events, "event_doc": doc, "event_doc_path": doc_path})

if __name__ == '__main__':
    app.run(debug=True)
