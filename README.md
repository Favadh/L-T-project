# Car Segmentation Web App (L&T EduTech – Project 3)

A lightweight Flask web application deploying the **K-Means Car Segmentation** model from `LT_Project3_Favadh_Cars_With_Descriptions.ipynb`.

## Tech Stack
- **Backend & ML:** Python, Flask, Scikit-learn (`StandardScaler`, `KMeans`, `PCA`), Pandas, Joblib
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Chart.js

## Project Structure
- `train_model.py` — Loads `data/jkcars.csv`, preprocesses features (`Volume`, `Weight`, `CO2`), selects `K` via silhouette score, fits `KMeans` and `PCA`, and exports `model/car_segmentation_bundle.joblib`.
- `app.py` — Flask server exposing `/`, `/api/health`, `/api/overview`, and `/api/predict`.
- `templates/index.html`, `static/style.css`, `static/app.js` — Interactive dashboard with live prediction, PCA 2D cluster scatter plot, Elbow/Silhouette charts, and dataset explorer.

## Quick Start
```bash
pip install -r requirements.txt
python train_model.py
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Deploy on Vercel
This repo includes `vercel.json` and the pre-trained `model/car_segmentation_bundle.joblib` bundle:
1. Push the project to GitHub.
2. Import the repository in [vercel.com](https://vercel.com) (Framework Preset: **Other**, Root Directory: `./`) and click **Deploy**.

