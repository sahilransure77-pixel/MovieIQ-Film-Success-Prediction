# MovieIQ – Predictive Analytics on Film Success

A complete Machine Learning, Statistical Inference, and Exploratory Analytics application that predicts commercial box office success (`Revenue > Budget`) using strictly pre-release film attributes.

## Project Structure

```text
MovieIQ/
├── MovieIQ.py                # Main Streamlit application & ML pipeline
├── .streamlit/
│   └── config.toml           # Dark UI theme configuration
├── data/
│   └── movies.csv            # Dataset (budget, revenue, popularity, runtime, vote_average, title, genres)
├── assets/
│   └── movieiq_logo.svg      # Brand mark asset
├── models/
│   └── random_forest_movieiq.joblib  # Saved Random Forest model artifact (auto-generated on run)
├── requirements.txt          # Python package dependencies
└── README.md                 # Documentation & execution guide
```

## Key Capabilities

- **Data Preparation & Feature Engineering**: Handles missing values, filters zero-budget and zero-revenue entries, parses multi-format genre fields, constructs `log_budget` and `genre_count`, and defines the binary target (`1` if `revenue > budget` else `0`).
- **Exploratory Data Analysis (EDA)**: Generates 7 Matplotlib/Seaborn charts including Budget vs. Revenue scatter with break-even threshold, genre counts, genre-wise success rates, popularity/runtime/vote-average boxplots, and a Pearson correlation heatmap.
- **Statistical Hypothesis Testing**: Executes two-sample Welch's T-Tests and Chi-Square Tests of Independence via SciPy with explicit hypotheses, test statistics, and p-values at $\alpha = 0.05$.
- **Leakage-Free Machine Learning**: Trains a `RandomForestClassifier` exclusively on pre-release inputs (`budget`, `log_budget`, `popularity`, `runtime`, `vote_average`, `genre_count`, and one-hot genre indicators), strictly excluding `revenue` and `ROI`. Persists trained models in `models/`.
- **Interactive Predictor**: Accepts custom budget, popularity, runtime, vote average, and genres to output live class predictions and calibrated probabilities.

## Running Locally in VS Code

1. Open the `MovieIQ/` folder in VS Code and open the integrated terminal.
2. (Recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the Streamlit application:
   ```bash
   streamlit run MovieIQ.py
   ```

## Deploying to Streamlit Community Cloud

1. Push the `MovieIQ/` directory contents to a GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io) with your GitHub account.
3. Click **New app**, select your repository and branch, and set **Main file path** to `MovieIQ.py` (or `MovieIQ/MovieIQ.py` if nested).
4. Click **Deploy** — Streamlit Cloud automatically installs packages from `requirements.txt` and starts the dashboard.
