# 📱 Smartphone Price Predictor

An end-to-end Machine Learning web application that predicts smartphone launch prices in **USD** and **Ghanaian Cedis (GHS)** based on hardware specifications, paired with responsive multi-device visuals and bespoke studio imagery.

🔗 **Live Demo:** [Add your Streamlit URL here after deploying]

## Key Features
* **ML Price Prediction:** Trained on 929 cleaned real smartphones (`930` raw catalog entries) using a Scikit-learn `Pipeline` and `RandomForestRegressor` (**R² = 0.90**, **MAE = $90.03**).
* **Live Currency Conversion:** Automatically fetches real-time USD-to-GHS exchange rates via ExchangeRate-API with a `11.89` GHS offline fallback and editable rate box.
* **Interactive Visual Blueprints & Studio UI:** Full-width responsive layout across desktop, tablet, and smartphone screens featuring live SVG hardware schematics, a market-tier price gauge, studio device illustrations, Random Forest feature importance visualization, and a filterable catalog browser.

## Tech Stack
* **Data & ML:** Python, Pandas, NumPy, Scikit-learn, Joblib
* **Web App & Visuals:** Streamlit, Altair, ExchangeRate-API

## Run Locally
```bash
git clone https://github.com/alidumaltiti/ai_ml_projects.git
cd ai_ml_projects/smartphone-price-predictor
pip install -r requirements.txt
streamlit run app.py
```

## Deploying on Streamlit Community Cloud
Because this project lives inside a subfolder of `alidumaltiti/ai_ml_projects`, set **Main file path** to:
```text
smartphone-price-predictor/app.py
```
