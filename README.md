# 🔎 ReviewLens
**An AI-assisted product review analytics and recommendation system**

Upload raw product reviews and get: what customers like, what they hate, how you compare with competitors,
prioritised recommendations, and a downloadable PDF report.

## Project files
| File | Purpose |
|---|---|
| `ReviewLens_Capstone_Notebook.ipynb` | Google Colab notebook: builds, tests and explains every step (EDA, cleaning, sentiment, aspects, comparison, recommendations, ML) |
| `analysis.py` | The same functions as the notebook, saved as a reusable module |
| `app.py` | Streamlit web app. Imports `analysis.py` and runs it on the uploaded file |
| `data/raw_reviews.csv` | Sample dataset (wireless earbuds, 5,689 reviews) |
| `requirements.txt` | Libraries needed to run / deploy |
| `.streamlit/config.toml` | App colours and upload limit |

## How it works
```
Raw CSV  ->  web app  ->  analysis.py  ->  clean -> sentiment (VADER) -> aspects
                                         -> competitor comparison -> recommendations
         ->  charts, recommendations, PDF/CSV downloads
```
Colab is only used for development and documentation. It is not connected to the app at run time.

## Run the notebook (Google Colab)
1. Go to colab.research.google.com -> File -> Upload notebook -> choose `ReviewLens_Capstone_Notebook.ipynb`.
2. Run all cells (Runtime -> Run all). When asked, upload `raw_reviews.csv`.

## Run the web app on your computer
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the link shown (usually http://localhost:8501). Upload your own CSV files, or tick the sample dataset box.

## Deploy free on Streamlit Community Cloud
1. Create a GitHub repository and upload everything in this folder (keep the `data/` and `.streamlit/` folders).
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose your repository, branch `main`, main file `app.py`, then **Deploy**.
4. After a few minutes you get a public link to put in your report.

## Input files
| Upload box | Product name column |
|---|---|
| Your company's reviews | Optional (the app asks for the name) |
| Competitor reviews | Optional (the app asks for the name) |
| Mixed reviews | **Required** (the file is rejected without it) |

Every file needs a review text column (`review_text`, `review`, `text` or `comment`).
Optional: `brand`, `rating`, `review_date`, `platform`. Choose your product and competitors, then click **Analyse reviews**.

## Limitations
Sentiment uses a pre-trained lexicon model (VADER) that can misread sarcasm. Aspects are found with keyword lists made for
earbuds (edit `ASPECT_KEYWORDS` in `analysis.py` for other products). Reviews may include fake feedback, and forum posts are
not verified purchases.
