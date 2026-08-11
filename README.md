# Glacier Retreat and Streamflow Dynamics: A Case Study of the Nooksack River

A 40-year analysis of how retreat of the Coleman Glacier (Mount Baker, WA) relates to late-summer streamflow in the North Fork Nooksack River, using Google Earth Engine (Landsat, PRISM), USGS NWIS discharge records, and Random Forest / linear regression models to evaluate glacier retreat and climate variability as predictors of melt-season flow.

## Project Structure
```
glacier-streamflow-analysis/
├── data/                     # Glacier area, climate, and streamflow CSVs
├── figures/                  # Saved visualizations for trends and model diagnostics
├── src/
│   └── modeling_utils.py     # Hydrologic metrics (NSE, KGE, PBIAS) and ML training logic
├── notebooks/
│   ├── 01_gee_glacier_climate_data.ipynb
│   ├── 02_streamflow_dataset.ipynb
│   └── 03_streamflow_modeling.ipynb
└── README.md
```

## Notebooks
Each notebook lists its objectives, data sources, and outputs at the top.

1. **`01_gee_glacier_climate_data.ipynb`**: extracts annual Coleman Glacier area from Landsat imagery and late-summer climate variables (temperature, precipitation) from PRISM, via Google Earth Engine.
2. **`02_streamflow_dataset.ipynb`**: retrieves and processes 40 years of daily USGS discharge data for the North Fork Nooksack River, with stationarity testing and peak-flow analysis.
3. **`03_streamflow_modeling.ipynb`**: engineers lagged hydrologic features and trains/evaluates Multiple Linear Regression and Random Forest models to predict late-summer streamflow.

## Getting Started

**Prerequisites**
1. A Google Earth Engine account (required for notebook 01).
2. Environment requirements: `pip install -r requirements.txt`

**Run the notebooks in order:**

```
jupyter notebook notebooks/01_gee_glacier_climate_data.ipynb
```

Repeat for `02`, `03`.

## Results
For the full analysis and findings, see the [project writeup](https://michelle-kearney.notion.site/Predicting-Streamflow-from-Glacier-Retreat-Remote-Sensing-on-the-Nooksack-River-38262cacc0f1809ead96d39273ce3fff?pvs=74).


## 📝 Author
**Michelle Kearney**, 2026 | [Linkedin](https://www.linkedin.com/in/michelle-kearney/)