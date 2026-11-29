# 📡 App Radar — Early Warning & Competitor Intelligence for Mobile Apps

Search any app on Google Play, compare it with 2–4 competitors, detect critical complaints
(≤ 2★) with machine learning, and get an AI executive report.

## Features
- Live Google Play search and review scraping (`google-play-scraper`)
- Text cleaning (English + Arabic normalization) and 6 engineered numeric features
- Logistic Regression vs Random Forest (`random_state=42`), winner chosen by **Recall**
- Competitor dashboard, early-warning alert, live review triage with recommended action
- Executive report with Gemini 2.5 Flash (rule-based fallback if no key), CSV / TXT export

## Project structure
```
app.py                  # Streamlit UI
requirements.txt
src/scraper.py          # search + reviews
src/features.py         # cleaning + features + target
src/modeling.py         # training + comparison
src/report.py           # report, triage, summary
.streamlit/config.toml  # theme
.streamlit/secrets.toml.example
```

## Run locally
```bash
python -m pip install -r requirements.txt
# optional (Windows CMD):  set GEMINI_API_KEY=your_key
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repo to GitHub. 2. share.streamlit.io → Create app → pick repo, branch `main`, file `app.py`.
3. Advanced settings → Python 3.12 → Secrets: `GEMINI_API_KEY = "..."`. 4. Deploy.

## Security
The API key is never in the code: it is read from Streamlit Secrets or an environment variable.
