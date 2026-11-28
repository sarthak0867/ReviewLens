"""
ReviewLens - analysis engine
============================
All of the project's logic lives here as reusable functions.

* The Colab notebook builds and explains these functions step by step.
* The Streamlit web app (app.py) imports and runs the same functions on any
  reviews CSV that the user uploads.

Pipeline:  raw CSV -> standardize -> clean -> sentiment -> aspects
           -> competitor comparison -> recommendations -> report
"""

import io
import re

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# 1. SETTINGS
# ---------------------------------------------------------------------------

# Column names we expect internally, with the alternatives we accept in an upload.
COLUMN_ALIASES = {
    "product_name": ["product_name", "product", "product title", "item", "model", "asin"],
    "brand": ["brand", "company", "manufacturer", "make"],
    "review_text": ["review_text", "review", "text", "review_body", "content", "comment", "body"],
    "rating": ["rating", "stars", "star_rating", "score", "review_rating"],
    "review_date": ["review_date", "date", "reviewed_at", "timestamp", "review_time", "created_at"],
    "platform": ["platform", "source", "site", "website", "marketplace"],
    "review_id": ["review_id", "id", "reviewid"],
}
REQUIRED_COLUMNS = ["product_name", "review_text"]

# Words/phrases that identify each product aspect (regular expressions).
ASPECT_KEYWORDS = {
    "Sound quality": r"\bsound\w*|\baudio\b|\bclarity\b|\btreble\b|\bvocals?\b|\bcrisp\b|\bvolume\b|\bloud\w*",
    "Bass": r"\bbass\w*|\bwoofer\b|\blow frequenc\w*",
    "Battery life": r"\bbatter\w*|\bbackup\b|\bplay ?time\b|\bhours? of (?:music|playback|use|playtime)\b|\bdrain\w*",
    "Charging": r"\bcharg\w*|\busb\b|\btype[- ]?c\b",
    "Price & value": r"\bpric\w*|\bvalue\b|\bworth\b|\bmoney\b|\bcost\w*|\bcheap\b|\bexpensive\b|\bbudget\b|\baffordab\w*|\boverpriced\b",
    "Comfort & fit": r"\bcomfort\w*|\bfit\w*|\bear ?tips?\b|\bear ?hooks?\b|\bear pain\b|\blightweight\b|\bslip\w*|\bfalls? out\b|\btight\b|\bloose\b",
    "Build & durability": r"\bbuild\b|\bdurab\w*|\bsturdy\b|\bflimsy\b|\bplastic\b|\bbroke\w*|\bcrack\w*|\bdamag\w*|\bdefect\w*|\bstopp?ed working\b|\bstop working\b|\bdied\b|\bdead\b|\blasted\b|\bmaterial\b",
    "Connectivity (Bluetooth)": r"\bbluetooth\b|\bpair\w*|\bconnect\w*|\bdisconnect\w*|\blatency\b|\blag\b|\bsignal\b|\bdropouts?\b",
    "Microphone & calls": r"\bmic\b|\bmicrophone\b|\bcalls?\b|\bcalling\b|\bvoice quality\b",
    "Noise cancellation": r"\bnoise\b|\banc\b|\bcancell?ation\b|\bisolation\b|\bambient\b|\btransparency\b",
    "Design & looks": r"\bdesign\w*|\blooks?\b|\bcolou?rs?\b|\bstylish\b|\bsleek\b|\bappearance\b",
    "Delivery & packaging": r"\bdeliver\w*|\bpackag\w*|\bpacking\b|\bshipping\b|\barriv\w*",
    "Customer support & warranty": r"\bwarrant\w*|\bcustomer (?:care|service|support)\b|\bsupport\b|\brefund\w*|\breplace\w*|\breturn\w*|\bservice cent\w*|\bclaim\w*",
}
_ASPECT_REGEX = {a: re.compile(p, flags=re.IGNORECASE) for a, p in ASPECT_KEYWORDS.items()}

# Plain-language action for each aspect, used by the recommendation engine.
ASPECT_ACTIONS = {
    "Sound quality": "Review audio tuning and driver quality; publish honest sound specifications.",
    "Bass": "Re-tune the bass profile or offer an equaliser/bass-boost option.",
    "Battery life": "Improve battery capacity or power optimisation, and state realistic playtime claims.",
    "Charging": "Improve the charging port/cable quality and fast-charging reliability.",
    "Price & value": "Reconsider pricing, bundle accessories, or highlight value-for-money features.",
    "Comfort & fit": "Offer more ear-tip sizes and test ergonomics for longer wear.",
    "Build & durability": "Strengthen build quality and quality-control testing; extend or simplify warranty.",
    "Connectivity (Bluetooth)": "Upgrade the Bluetooth chip/firmware and fix pairing and dropout issues.",
    "Microphone & calls": "Improve microphone hardware and call noise suppression.",
    "Noise cancellation": "Improve noise isolation/ANC performance or clarify what the product offers.",
    "Design & looks": "Refresh colours and styling based on what customers praise or dislike.",
    "Delivery & packaging": "Fix packaging and logistics partners to avoid damaged or delayed deliveries.",
    "Customer support & warranty": "Speed up warranty claims, replacements and support response times.",
}

_analyzer = SentimentIntensityAnalyzer()


# ---------------------------------------------------------------------------
# 2. LOADING AND STANDARDISING
# ---------------------------------------------------------------------------

def load_reviews(source):
    """Read a reviews CSV from a file path or an uploaded file object."""
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not read the file. Please save it as a UTF-8 CSV.")


def standardize_columns(df):
    """Rename columns to our standard names and make sure the required ones exist."""
    df = df.copy()
    lookup = {c.strip().lower(): c for c in df.columns}
    rename = {}
    for standard, options in COLUMN_ALIASES.items():
        for option in options:
            if option in lookup:
                rename[lookup[option]] = standard
                break
    df = df.rename(columns=rename)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. "
            f"Your file needs at least a product name and the review text. "
            f"Columns found: {list(df.columns)}"
        )

    # Optional columns: create sensible defaults when they are absent.
    if "brand" not in df.columns:
        df["brand"] = df["product_name"].astype(str).str.split().str[0]
    for col in ("rating", "review_date", "platform"):
        if col not in df.columns:
            df[col] = np.nan if col != "platform" else "Unknown"
    if "review_id" not in df.columns:
        df["review_id"] = [f"r{i}" for i in range(len(df))]

    keep = ["review_id", "product_name", "brand", "platform", "review_text", "rating", "review_date"]
    return df[keep]


# ---------------------------------------------------------------------------
# 2b. SEVERAL UPLOADED FILES (used by the web app)
# ---------------------------------------------------------------------------

_EXTRA_ALIASES = {"product_name": ["productname", "product_title", "product name"]}


def find_column(df, standard):
    """Return the uploaded file's column that matches a standard name, or None."""
    def key(name):
        return re.sub(r"[\s_\-]+", "", str(name).strip().lower())

    lookup = {key(c): c for c in df.columns}
    for option in COLUMN_ALIASES[standard] + _EXTRA_ALIASES.get(standard, []):
        if key(option) in lookup:
            return lookup[key(option)]
    return None


def _filled(series):
    """True where a cell holds real text (not empty or missing)."""
    return series.notna() & (series.astype(str).str.strip() != "")


def inspect_upload(df):
    """Describe an uploaded table: does it have review text and product names?"""
    product_col = find_column(df, "product_name")
    if product_col is not None and not _filled(df[product_col]).any():
        product_col = None                      # the column exists but is completely empty
    return {
        "text_col": find_column(df, "review_text"),
        "product_col": product_col,
        "unnamed_rows": int((~_filled(df[product_col])).sum()) if product_col is not None else 0,
    }


CATEGORY_KEYWORDS = [
    ("Smartwatch", r"watch|smart ?band|fitness band"),
    ("Power bank", r"power ?bank|\bmah\b|\b\d{2}k\b"),
    ("Earbuds & headphones", r"ear ?(?:bud|phone|pod)|buds|pods|headphone|headset|neckband|airdopes"),
    ("Speaker", r"speaker|soundbar"),
    ("Charger & cable", r"charger|cable|adapter"),
    ("Smartphone", r"smartphone|\bphone\b|\bmobile\b"),
    ("Laptop", r"laptop|notebook"),
]


def guess_category(product_name):
    """Guess a category from words in the product name."""
    for category, pattern in CATEGORY_KEYWORDS:
        if re.search(pattern, str(product_name), flags=re.IGNORECASE):
            return category
    return "Not set"


def assign_categories(data):
    """One category per product: taken from the file if present, otherwise guessed."""
    def pick(name, group):
        given = group["category"].dropna().astype(str).str.strip()
        given = given[given != ""]
        return given.iloc[0] if len(given) else guess_category(name)

    found = {name: pick(name, group) for name, group in data.groupby("product_name")}
    return data["product_name"].map(found)


def split_multi_product(df):
    """
    A row tagged 'Product A; Product B' is counted under A and under B.
    Parts of the review that name only the OTHER product are left out, and a listed
    product is skipped when the text names other listed products but not this one.
    """
    names_per_row = df["product_name"].astype(str).apply(
        lambda v: list(dict.fromkeys(p.strip() for p in re.split(r"[;|]", v) if p.strip())))
    if not (names_per_row.str.len() > 1).any():
        return df

    rows = []
    for (_, row), names in zip(df.iterrows(), names_per_row):
        if len(names) <= 1:
            rows.append(row)
            continue
        text = str(row["review_text"]) if pd.notna(row["review_text"]) else ""
        named = [n for n in names if n.lower() in text.lower()]
        clauses = split_sentences(text)
        for name in names:
            if named and name not in named:
                continue
            kept = [c for c in clauses
                    if name.lower() in c.lower() or not any(n.lower() in c.lower() for n in names)]
            new_row = row.copy()
            new_row["product_name"] = name
            if named and len(kept) < len(clauses):
                new_row["review_text"] = " ".join(c.rstrip(" ,.;!?") + "." for c in kept)
            rows.append(new_row)
    return pd.DataFrame(rows, columns=df.columns).reset_index(drop=True)


def prepare_upload(df, role, product_name=None):
    """
    Standardise one uploaded file.
    role = "own", "competitor" or "mixed".
    A mixed file MUST have a product column. An own/competitor file without one
    is accepted when the user supplies the product name.
    """
    info = inspect_upload(df)
    if info["text_col"] is None:
        raise ValueError("No review text column found. Name it 'review_text', 'review', 'text' or 'comment'.")

    df = df.copy()
    if info["product_col"] is None:
        if role == "mixed":
            raise ValueError("This mixed file has no product name column, so reviews of different products "
                             "cannot be told apart. Add a 'product_name' column and upload it again.")
        if not str(product_name or "").strip():
            raise ValueError("Enter the product name this file is about.")
        empty_col = find_column(df, "product_name")
        if empty_col is not None:
            df = df.drop(columns=empty_col)
        df["product_name"] = str(product_name).strip()
    else:
        df = df[_filled(df[info["product_col"]])].rename(columns={info["product_col"]: "product_name"})

    for standard in ("review_text", "brand", "rating", "review_date", "platform", "review_id"):
        column = find_column(df, standard)
        if column is not None and column != standard:
            df = df.rename(columns={column: standard})

    df = split_multi_product(df.reset_index(drop=True))
    category_col = next((c for c in df.columns if str(c).strip().lower()
                         in ("category", "product_category", "product category")), None)
    category = df[category_col].reset_index(drop=True) if category_col is not None else np.nan

    out = standardize_columns(df).reset_index(drop=True)
    out["category"] = category
    out["product_name"] = out["product_name"].astype(str).str.strip()
    first_word = out["product_name"].str.split().str[0]
    out["brand"] = out["brand"].where(_filled(out["brand"]), first_word).astype(str).str.strip()
    out["platform"] = out["platform"].where(_filled(out["platform"]), "Unknown")
    # parse dates file by file, because different files may use different date formats
    dates = pd.to_datetime(out["review_date"], errors="coerce", utc=True)
    out["review_date"] = dates.dt.tz_localize(None)
    return out


def combine_uploads(frames):
    """Join several prepared files into one table with unique review ids."""
    data = pd.concat(frames, ignore_index=True)
    for column in ("product_name", "brand"):
        # treat 'boat 255' and 'boAt 255' as the same name
        first_spelling = data.groupby(data[column].str.casefold())[column].transform("first")
        data[column] = first_spelling
    ids = data["review_id"].astype(str)
    clash = data["review_id"].isna() | ids.duplicated(keep=False)
    data["review_id"] = np.where(clash, ids + "-" + data.index.astype(str), ids)
    return data


# ---------------------------------------------------------------------------
# 3. CLEANING
# ---------------------------------------------------------------------------

def _tidy_text(text):
    """Light clean-up that keeps the wording (VADER likes capitals, '!' and emojis)."""
    text = str(text)
    text = re.sub(r"[\u200b\u200c\u200d\ufeff\xa0]", " ", text)   # hidden characters
    text = re.sub(r"<[^>]+>", " ", text)                          # HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)                 # links
    text = re.sub(r"\s+", " ", text)                              # extra spaces
    return text.strip()


def _normalise_text(text):
    """Lower-case text with only letters/numbers - used for keywords and ML."""
    return re.sub(r"[^a-z0-9\s]", " ", text.lower()).strip()


def clean_reviews(df, min_words=4):
    """
    Clean a standardised reviews table.
    Returns (clean_df, log) where log lists how many rows each step removed.
    """
    log = {"rows_in": len(df)}
    df = df.copy()

    df["product_name"] = df["product_name"].astype(str).str.strip()
    df["brand"] = df["brand"].astype(str).str.strip()
    df["platform"] = df["platform"].astype(str).str.strip()

    df["review_text"] = df["review_text"].apply(lambda t: _tidy_text(t) if pd.notna(t) else "")
    before = len(df)
    df = df[df["review_text"].str.split().str.len() >= min_words]
    log["removed_empty_or_too_short"] = before - len(df)

    before = len(df)
    key = df["product_name"].str.lower() + "||" + df["review_text"].str.lower()
    df = df[~key.duplicated(keep="first")]
    log["removed_duplicates"] = before - len(df)

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df.loc[~df["rating"].between(1, 5), "rating"] = np.nan
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")

    # Forum posts (Hacker News, StackExchange, Reddit...) are discussions, not store reviews.
    is_forum = df["platform"].str.contains(r"hacker news|stackexchange|reddit|forum", case=False, regex=True)
    df["source_type"] = np.where(is_forum, "Forum discussion", "Retail review")

    df["cleaned_review"] = df["review_text"].apply(_normalise_text)
    df["word_count"] = df["review_text"].str.split().str.len()

    df = df.reset_index(drop=True)
    log["rows_out"] = len(df)
    return df, log


# ---------------------------------------------------------------------------
# 4. SENTIMENT (pre-trained VADER model)
# ---------------------------------------------------------------------------

def get_sentiment_score(text):
    """Return VADER's compound score: -1 (very negative) to +1 (very positive)."""
    return _analyzer.polarity_scores(str(text))["compound"]


def label_sentiment(score):
    """Convert a score to a label using VADER's standard cut-offs."""
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def add_sentiment(df):
    """Add sentiment_score, sentiment and confidence_score columns."""
    df = df.copy()
    df["sentiment_score"] = df["review_text"].apply(get_sentiment_score)
    df["sentiment"] = df["sentiment_score"].apply(label_sentiment)
    df["confidence_score"] = df["sentiment_score"].abs()
    return df


# ---------------------------------------------------------------------------
# 5. ASPECT-BASED SENTIMENT
# ---------------------------------------------------------------------------

_SPLIT = re.compile(r"(?<=[.!?])\s+|[\n;]+|\s+(?:but|however|although|though)\s+", flags=re.IGNORECASE)


def split_sentences(text):
    """Split a review into short clauses so each aspect gets its own sentiment."""
    return [p.strip() for p in _SPLIT.split(text) if p and len(p.strip()) > 3]


def extract_aspects(df, patterns=None):
    """
    For every clause that mentions an aspect, score the clause with VADER.
    patterns = optional {area: regular expression}; the earbud lists are used when it is None.
    Returns one row per (review, aspect) mention.
    """
    regexes = _ASPECT_REGEX if patterns is None else {
        area: re.compile(p, flags=re.IGNORECASE) for area, p in patterns.items()}
    rows = []
    for rec in df[["review_id", "product_name", "brand", "source_type", "review_text"]].itertuples(index=False):
        for sentence in split_sentences(rec.review_text):
            hits = [a for a, rx in regexes.items() if rx.search(sentence)]
            if not hits:
                continue
            score = get_sentiment_score(sentence)
            for aspect in hits:
                rows.append((rec.review_id, rec.product_name, rec.brand, rec.source_type,
                             aspect, sentence, score))
    out = pd.DataFrame(rows, columns=["review_id", "product_name", "brand", "source_type",
                                      "aspect", "sentence", "score"])
    out["label"] = out["score"].apply(label_sentiment)
    return out


def aspect_summary(aspects, reviews, group_by="brand"):
    """
    Summarise each aspect for each brand/product:
    mentions, how many reviews mention it, average score, % positive/negative.
    """
    totals = reviews.groupby(group_by)["review_id"].nunique().rename("total_reviews")
    g = aspects.groupby([group_by, "aspect"])
    summary = g.agg(
        mentions=("score", "size"),
        reviews_mentioning=("review_id", "nunique"),
        avg_score=("score", "mean"),
        pct_positive=("label", lambda s: (s == "Positive").mean()),
        pct_negative=("label", lambda s: (s == "Negative").mean()),
    ).reset_index()
    summary = summary.merge(totals, left_on=group_by, right_index=True)
    summary["mention_rate"] = summary["reviews_mentioning"] / summary["total_reviews"]
    summary["net_sentiment"] = summary["pct_positive"] - summary["pct_negative"]
    return summary.round(3)


# ---------------------------------------------------------------------------
# 6. WHAT PEOPLE LIKE / HATE (frequent phrases)
# ---------------------------------------------------------------------------

def top_phrases(df, sentiment_label, n=15, ngram=(2, 2)):
    """
    Phrases that stand out in Positive or Negative reviews (e.g. 'stopped working').
    Phrases are ranked by how much MORE often they appear in this sentiment than in
    the other reviews, so generic phrases like 'sound quality' do not dominate.
    """
    from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

    is_label = (df["sentiment"] == sentiment_label).values
    if is_label.sum() < 5 or (~is_label).sum() < 5:
        return pd.DataFrame(columns=["phrase", "count"])
    extra_stops = {"product", "earphones", "earphone", "earbuds", "headphones", "boat", "jbl", "bought",
                   "buy", "buying", "use", "using", "just", "really", "one", "got", "amazon", "flipkart"}
    stops = list(ENGLISH_STOP_WORDS.union(extra_stops))
    vec = CountVectorizer(ngram_range=ngram, stop_words=stops, min_df=3, max_features=5000)
    try:
        counts = vec.fit_transform(df["cleaned_review"])
    except ValueError:
        return pd.DataFrame(columns=["phrase", "count"])
    in_label = np.asarray(counts[is_label].sum(axis=0)).ravel()
    elsewhere = np.asarray(counts[~is_label].sum(axis=0)).ravel()
    # difference in usage rate (per review) between this sentiment and the rest
    stand_out = in_label / is_label.sum() - elsewhere / (~is_label).sum()
    out = pd.DataFrame({"phrase": vec.get_feature_names_out(), "count": in_label, "stand_out": stand_out})
    out = out[out["count"] >= 3].sort_values("stand_out", ascending=False).head(n)
    return out[["phrase", "count"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 7. COMPETITOR COMPARISON
# ---------------------------------------------------------------------------

def compare_with_competitors(aspects, reviews, target, competitors, group_by="brand"):
    """
    Compare the target brand/product with its competitors, aspect by aspect.
    Returns one row per aspect with target stats, pooled competitor stats and the gap.
    """
    comp_set = set(competitors)
    a = aspects[aspects[group_by].isin([target] + list(comp_set))].copy()
    r = reviews[reviews[group_by].isin([target] + list(comp_set))].copy()
    a["_grp"] = np.where(a[group_by] == target, "Target", "Competitors")
    r["_grp"] = np.where(r[group_by] == target, "Target", "Competitors")
    s = aspect_summary(a, r, group_by="_grp")

    t = s[s["_grp"] == "Target"].set_index("aspect")
    c = s[s["_grp"] == "Competitors"].set_index("aspect")
    out = pd.DataFrame(index=sorted(set(t.index) | set(c.index)))
    out.index.name = "aspect"
    out["target_mentions"] = t["mentions"]
    out["target_mention_rate"] = t["mention_rate"]
    out["target_score"] = t["avg_score"]
    out["target_pct_positive"] = t["pct_positive"]
    out["target_pct_negative"] = t["pct_negative"]
    out["competitor_mentions"] = c["mentions"]
    out["competitor_score"] = c["avg_score"]
    out["gap"] = (out["target_score"] - out["competitor_score"]).round(3)
    return out.reset_index()


# ---------------------------------------------------------------------------
# 8. RULE-BASED RECOMMENDATIONS (explainable)
# ---------------------------------------------------------------------------

def generate_recommendations(comparison, min_mentions=15, neg_threshold=0.30, gap_threshold=0.10):
    """
    Turn the comparison table into prioritised, explainable recommendations.

    Rules
    -----
    * Pain point : at least `neg_threshold` of the mentions are negative.
    * Gap        : target scores `gap_threshold` or more below competitors.
    * HIGH       : pain point AND gap          -> fix first
    * MEDIUM     : pain point OR gap           -> improve
    * STRENGTH   : positive and ahead of competitors -> promote
    * Aspects with fewer than `min_mentions` mentions are skipped (too little evidence).
    """
    rows = []
    for r in comparison.itertuples(index=False):
        if pd.isna(r.target_mentions) or r.target_mentions < min_mentions:
            continue
        has_comp = pd.notna(r.competitor_score)
        pain = r.target_pct_negative >= neg_threshold
        gap = has_comp and r.gap <= -gap_threshold
        ahead = has_comp and r.gap >= gap_threshold and r.target_pct_positive >= 0.5

        evidence = (f"Mentioned in {r.target_mention_rate:.0%} of reviews ({int(r.target_mentions)} mentions); "
                    f"{r.target_pct_negative:.0%} negative, {r.target_pct_positive:.0%} positive")
        if has_comp:
            evidence += f"; score {r.target_score:+.2f} vs competitors {r.competitor_score:+.2f} (gap {r.gap:+.2f})"

        if pain and gap:
            priority, kind = "High", "Fix first"
        elif pain or gap:
            priority, kind = "Medium", "Improve"
        elif ahead:
            priority, kind = "Strength", "Promote"
        else:
            priority, kind = "Maintain", "Keep monitoring"

        action = ASPECT_ACTIONS.get(r.aspect, "Investigate customer feedback on this aspect.")
        if kind == "Promote":
            action = f"Highlight this in marketing - customers rate it better than competitors' products."
        elif kind == "Keep monitoring":
            action = "No urgent action. Keep monitoring customer feedback."

        impact = r.target_mention_rate * (r.target_pct_negative + (max(0, -r.gap) if has_comp else 0))
        rows.append((r.aspect, priority, kind, action, evidence, round(impact, 4)))

    order = {"High": 0, "Medium": 1, "Maintain": 2, "Strength": 3}
    out = pd.DataFrame(rows, columns=["aspect", "priority", "type", "recommendation", "evidence", "impact_score"])
    if out.empty:
        return out
    out["_o"] = out["priority"].map(order)
    return out.sort_values(["_o", "impact_score"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 9. VALIDATION AND SIMPLE MACHINE LEARNING
# ---------------------------------------------------------------------------

def rating_to_label(rating):
    """4-5 stars = Positive, 1-2 stars = Negative, 3 stars = ignored (None)."""
    if pd.isna(rating) or rating == 3:
        return None
    return "Positive" if rating >= 4 else "Negative"


def validate_vader_against_ratings(df):
    """
    How often does VADER agree with the star rating?
    Neutral predictions are counted as wrong in 'strict' accuracy.
    """
    d = df.dropna(subset=["rating"]).copy()
    d["true_label"] = d["rating"].apply(rating_to_label)
    d = d.dropna(subset=["true_label"])
    if d.empty:
        return None
    strict = (d["sentiment"] == d["true_label"]).mean()
    non_neutral = d[d["sentiment"] != "Neutral"]
    two_class = (non_neutral["sentiment"] == non_neutral["true_label"]).mean()
    cm = pd.crosstab(d["true_label"], d["sentiment"], rownames=["Star rating says"], colnames=["VADER says"])
    return {"n": len(d), "strict_accuracy": strict, "two_class_accuracy": two_class, "confusion_matrix": cm}


def train_and_evaluate_classifier(df, test_size=0.2, random_state=42):
    """
    OPTIONAL ML STEP - train our own model and compare it with VADER.
    Labels come from star ratings (4-5 = Positive, 1-2 = Negative).
    TF-IDF turns text into numbers; Logistic Regression learns from the 80% training split
    and is tested on the unseen 20%.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline

    d = df.dropna(subset=["rating"]).copy()
    d["label"] = d["rating"].apply(rating_to_label)
    d = d.dropna(subset=["label"])
    if len(d) < 100 or d["label"].nunique() < 2:
        return None

    X_train, X_test, y_train, y_test = train_test_split(
        d["cleaned_review"], d["label"], test_size=test_size, random_state=random_state, stratify=d["label"])

    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, stop_words="english"),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    # VADER on exactly the same unseen test reviews (two-class: Positive vs Negative).
    vader_scores = d.loc[X_test.index, "sentiment_score"]
    vader_pred = np.where(vader_scores >= 0, "Positive", "Negative")

    tfidf, clf = model.steps[0][1], model.steps[1][1]
    words = np.array(tfidf.get_feature_names_out())
    coefs = clf.coef_[0]                       # classes_ sorted: Negative, Positive
    order = np.argsort(coefs)
    return {
        "n_train": len(X_train),
        "n_test": len(X_test),
        "model_accuracy": accuracy_score(y_test, pred),
        "vader_accuracy": accuracy_score(y_test, vader_pred),
        "report": pd.DataFrame(classification_report(y_test, pred, output_dict=True)).T.round(3),
        "confusion_matrix": pd.DataFrame(confusion_matrix(y_test, pred, labels=["Negative", "Positive"]),
                                         index=["Actual Negative", "Actual Positive"],
                                         columns=["Predicted Negative", "Predicted Positive"]),
        "top_negative_words": list(words[order[:12]]),
        "top_positive_words": list(words[order[::-1][:12]]),
        "model": model,
    }


# ---------------------------------------------------------------------------
# 9b. PRODUCT AREAS FOR ANY CATEGORY
# ---------------------------------------------------------------------------

# Areas that apply to almost every product
GENERAL_AREAS = ["Price & value", "Delivery & packaging", "Customer support & warranty"]

# Common words that are not product areas (verbs, describing words, filler)
_NOT_AREAS = set("""
able absolutely actually amazing awesome bad badly basic beautiful best better big bit bought box brand buy buying
came can cant clean cleans clear cleared come comes complete controls cool daily day days decent definitely did
didnt different does doesnt doing done dont dry dull easy especially excellent expected experience far fast feel
feels felt fine flaky flat fresh frizzy gave get gets getting give gives giving going good got great happy hardly
hard has having honestly horrible issue issues item itchy just keep kind know last leaked leaves less like liked
little long look looking looks lot love loved lovely made make makes making mine month months nice normal nothing
oily okay ordered overall overpriced particular people perfect pleasant poor pretty problem problems product
products purchase purchased quality quick quickly quite rating really received recently recommend regular review
rich rough satisfied say seems shiny silky small smooth soft strong stays super sure thing things think time times
tried try unpleasant use used uses using want waste wasted way week weeks went work worked working works worst
worth wow years keeps crashing crashes broke break breaks runs run fits fit drains drain scratches wrong right bright dim accurate confusing comfortable wet hot cold fine faster slower strong weak case reduced increased less much more nothing smooth amount badly broken sealed neat packed
""".split())

# Words already covered by the general areas
_GENERAL_WORDS = set("""
price priced prices value money cost costs cheap expensive budget affordable delivery delivered packaging packed
packing shipping arrived arrival warranty support customer service refund replacement replace return returned
""".split())


def suggest_areas(reviews, max_areas=10, min_share=0.04):
    """
    Suggest product areas from the words customers mention most.
    Returns a list of (area name, comma-separated words to look for).
    """
    from collections import Counter
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    skip = set(ENGLISH_STOP_WORDS) | _NOT_AREAS | _GENERAL_WORDS
    for column in ("brand", "category"):
        if column in reviews.columns:
            for value in reviews[column].dropna().astype(str).unique():
                skip.update(re.findall(r"[a-z]+", value.lower()))
    opinion = set(getattr(_analyzer, "lexicon", {}))        # words VADER treats as opinions

    def usable(word):
        return len(word) > 2 and word not in skip and not word.endswith("ly")

    words, pairs = Counter(), Counter()
    texts = reviews["review_text"].dropna().astype(str)
    for text in texts:
        found_words, found_pairs = set(), set()
        for clause in re.split(r"[.!?,;:\n]+", text.lower()):
            tokens = re.findall(r"[a-z]+", clause)
            found_words.update(t for t in tokens if usable(t) and t not in opinion)
            found_pairs.update((a, b) for a, b in zip(tokens, tokens[1:])
                               if usable(a) and usable(b) and a not in opinion)
        words.update(found_words)            # count each word once per review
        pairs.update(found_pairs)

    minimum = max(3, int(len(texts) * min_share))
    areas, used_in_pairs = [], set()
    # two-word areas such as "hair fall" or "battery life"
    for (a, b), count in pairs.most_common():
        if count >= minimum and count >= 0.6 * min(words[a] or count, words[b] or count):
            areas.append((f"{a} {b}", count))
            used_in_pairs.update((a, b))
    for word, count in words.most_common():
        if count < minimum:
            break
        if word in used_in_pairs:
            continue
        if word.endswith("s") and word[:-1] in words:      # merge simple plurals
            continue
        areas.append((word, count))

    areas.sort(key=lambda item: -item[1])
    return [(name.capitalize(), name) for name, _ in areas[:max_areas]]


def build_patterns(rows):
    """Turn (area, 'word, word') rows into search patterns, plus the general areas."""
    patterns = {area: ASPECT_KEYWORDS[area] for area in GENERAL_AREAS}
    for area, words in rows:
        terms = [w.strip().lower() for w in str(words).split(",") if w.strip()]
        name = str(area).strip()
        if name and terms:
            patterns[name] = "|".join(rf"\b{re.escape(t)}(?:s|es)?\b" for t in terms)
    return patterns


def generic_actions(recommendations):
    """Give areas without a hand-written action a clear action that names the area."""
    if recommendations is None or recommendations.empty:
        return recommendations
    out = recommendations.copy()
    custom = ~out["aspect"].isin(list(ASPECT_ACTIONS)) & out["priority"].isin(["High", "Medium"])
    out.loc[custom, "recommendation"] = out.loc[custom, "aspect"].map(
        lambda a: f"Study the complaints about '{a.lower()}' and improve this in the next product version.")
    return out


# ---------------------------------------------------------------------------
# 10. ONE-CALL PIPELINE (used by the web app)
# ---------------------------------------------------------------------------

def run_full_analysis(raw_df, patterns=None):
    """Standardise -> clean -> sentiment -> aspects. Returns everything the app needs."""
    std = standardize_columns(raw_df)
    clean, log = clean_reviews(std)
    scored = add_sentiment(clean)
    aspects = extract_aspects(scored, patterns)
    return {"reviews": scored, "aspects": aspects, "cleaning_log": log}


# ---------------------------------------------------------------------------
# 11. PDF REPORT (business report for the company)
# ---------------------------------------------------------------------------

PARITY = 0.05            # score difference smaller than this counts as "on par"
MIN_COMPETITOR = 5       # competitor mentions needed before we compare an aspect


def reliable_comparison(comparison, min_competitor=MIN_COMPETITOR):
    """Blank out competitor scores that rest on very few comments."""
    out = comparison.copy()
    thin = out["competitor_mentions"].fillna(0) < min_competitor
    out.loc[thin, ["competitor_score", "gap"]] = np.nan
    return out


def loves_and_hates(aspects, reviews, target, group_by="brand", min_mentions=15, top=5):
    """Split the target's aspects into what customers love and what they dislike."""
    a = aspects[aspects[group_by] == target]
    r = reviews[reviews[group_by] == target]
    if a.empty:
        empty = pd.DataFrame(columns=["aspect", "mentions", "pct_positive", "pct_negative"])
        return empty, empty
    s = aspect_summary(a, r, group_by=group_by)
    s = s[s["mentions"] >= min_mentions].copy()
    s["praise"] = s["mentions"] * s["pct_positive"]
    s["complaint"] = s["mentions"] * s["pct_negative"]
    pain = s["pct_negative"] >= 0.30
    loves = s[~pain & (s["pct_positive"] >= 0.40) & (s["pct_positive"] > s["pct_negative"])]
    hates = s[pain] if pain.any() else s[(s["pct_negative"] >= 0.15) & ~s["aspect"].isin(loves["aspect"])]
    return (loves.sort_values("praise", ascending=False).head(top),
            hates.sort_values("complaint", ascending=False).head(top))


def example_comment(aspects, target, aspect, positive, group_by="brand"):
    """One short, clear customer sentence that illustrates an aspect."""
    sub = aspects[(aspects[group_by] == target) & (aspects["aspect"] == aspect)]
    sub = sub[sub["label"] == ("Positive" if positive else "Negative")]
    sized = sub[sub["sentence"].str.split().str.len().between(5, 25)]
    sub = sized if not sized.empty else sub
    if sub.empty:
        return ""
    text = sub.sort_values("score", ascending=not positive)["sentence"].iloc[0]
    return text if len(text) <= 160 else text[:157].rsplit(" ", 1)[0] + "..."


def comparison_status(comparison, min_mentions=15):
    """Label every aspect as Ahead / Behind / On par, from the target's point of view."""
    c = reliable_comparison(comparison).dropna(subset=["gap"])
    c = c[c["target_mentions"] >= min_mentions].copy()
    c["status"] = np.select([c["gap"] >= PARITY, c["gap"] <= -PARITY], ["Ahead", "Behind"], "On par")
    return c.sort_values("gap")


def competitor_breakdown(aspects, comparison, target, competitors, group_by="brand", min_mentions=15):
    """Aspect-by-competitor table: who leads on each aspect."""
    stats = aspects[aspects[group_by].isin(competitors)].groupby([group_by, "aspect"])["score"].agg(["mean", "size"])
    rows = comparison[comparison["target_mentions"] >= min_mentions]
    table = pd.DataFrame(index=rows["aspect"].tolist(), columns=list(competitors), dtype=object)
    for r in rows.itertuples(index=False):
        for name in competitors:
            value = "No data"
            if (name, r.aspect) in stats.index and stats.loc[(name, r.aspect), "size"] >= MIN_COMPETITOR:
                gap = r.target_score - stats.loc[(name, r.aspect), "mean"]
                value = "You lead" if gap >= PARITY else "They lead" if gap <= -PARITY else "On par"
            table.loc[r.aspect, name] = value
    return table


def build_pdf_report(reviews, aspects, comparison, recommendations, target, competitors,
                     group_by="brand", min_mentions=15):
    """Create the business PDF report (returned as bytes) for the target vs competitors."""
    import datetime

    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (CondPageBreak, Image, KeepTogether, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)

    navy, ink, muted = colors.HexColor("#2F4157"), colors.HexColor("#27303B"), colors.HexColor("#6B7785")
    line, shade = colors.HexColor("#D5DBE3"), colors.HexColor("#F3F5F8")
    sage, rose, sand = colors.HexColor("#E6EFE8"), colors.HexColor("#F5E7E5"), colors.HexColor("#F5EFE0")
    width = A4[0] - 4 * cm

    def esc(t):
        # the built-in PDF fonts cannot draw emojis or non-Latin letters, so drop them
        t = str(t).encode("cp1252", "ignore").decode("cp1252")
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    body = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14, textColor=ink, spaceAfter=4)
    cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=11, spaceAfter=0)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=navy)
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=13, leading=17,
                        textColor=navy, spaceBefore=14, spaceAfter=7, keepWithNext=True)
    title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=20, leading=25,
                           textColor=navy)
    note = ParagraphStyle("note", parent=body, fontSize=8.5, leading=11, textColor=muted)

    def table(rows, widths, fills=()):
        data = [[Paragraph(esc(v), head if i == 0 else cell) for v in row] for i, row in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1)
        style = [("BACKGROUND", (0, 0), (-1, 0), shade),
                 ("LINEABOVE", (0, 0), (-1, 0), 1, navy),
                 ("LINEBELOW", (0, 0), (-1, -1), 0.5, line),
                 ("VALIGN", (0, 0), (-1, -1), "TOP"),
                 ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]
        style += [("BACKGROUND", (col, row), (col, row), colour) for col, row, colour in fills]
        t.setStyle(TableStyle(style))
        return t

    tgt = reviews[reviews[group_by] == target]
    mix = tgt["sentiment"].value_counts(normalize=True)
    loves, hates = loves_and_hates(aspects, reviews, target, group_by, min_mentions)
    status = comparison_status(comparison, min_mentions) if competitors else comparison.head(0)
    behind = status[status["status"] == "Behind"]["aspect"].tolist() if len(status) else []
    ahead = status[status["status"] == "Ahead"].sort_values("gap", ascending=False)["aspect"].tolist() \
        if len(status) else []
    recs = recommendations if recommendations is not None else pd.DataFrame()
    changes = recs[recs["priority"].isin(["High", "Medium"])] if not recs.empty else recs
    strengths = recs[recs["priority"] == "Strength"] if not recs.empty else recs

    # ---- title block
    story = [Paragraph("Customer Review Analysis Report", title),
             Paragraph(f"<b>Product:</b> {esc(target)}", body),
             Paragraph(f"<b>Compared with:</b> {esc(', '.join(map(str, competitors)) or 'No competitor selected')}", body),
             Paragraph(f"<b>Date:</b> {datetime.date.today():%d %B %Y}", body)]

    # ---- 1. summary
    rating = f"{tgt['rating'].mean():.1f} / 5" if tgt["rating"].notna().any() else "Not available"
    story += [Paragraph("1. Executive summary", h1),
              table([["Reviews analysed", "Average star rating", "Positive reviews", "Negative reviews"],
                     [f"{len(tgt):,}", rating, f"{mix.get('Positive', 0):.0%}", f"{mix.get('Negative', 0):.0%}"]],
                    [width / 4] * 4), Spacer(1, 8)]
    points = []
    if len(loves):
        points.append(f"<b>Customers love:</b> {esc(', '.join(loves['aspect'].head(3)))}.")
    if len(hates):
        points.append(f"<b>Customers complain about:</b> {esc(', '.join(hates['aspect'].head(3)))}.")
    if ahead:
        points.append(f"<b>Ahead of competitors on:</b> {esc(', '.join(ahead[:3]))}.")
    if behind:
        points.append(f"<b>Behind competitors on:</b> {esc(', '.join(behind[:3]))}.")
    if len(changes):
        points.append(f"<b>First change to make:</b> {esc(changes.iloc[0]['recommendation'])}")
    story += [Paragraph(p, body, bulletText="•") for p in points]

    # ---- 2 and 3. love / hate
    for heading, frame, positive, column, fill in (
            ("2. What customers love", loves, True, "pct_positive", sage),
            ("3. What customers dislike", hates, False, "pct_negative", rose)):
        story += [CondPageBreak(4 * cm), Paragraph(heading, h1)]
        if frame.empty:
            story.append(Paragraph("No area stands out clearly in the reviews analysed.", body))
            continue
        rows = [["Area", "Comments", "Positive" if positive else "Negative", "What a customer said"]]
        for r in frame.itertuples(index=False):
            quote = example_comment(aspects, target, r.aspect, positive, group_by)
            rows.append([r.aspect, f"{r.mentions:,}", f"{getattr(r, column):.0%}", f'"{quote}"' if quote else "-"])
        story.append(table(rows, [3.6 * cm, 2 * cm, 1.9 * cm, width - 7.5 * cm],
                           [(2, i, fill) for i in range(1, len(rows))]))

    # ---- 4. comparison
    story += [CondPageBreak(7 * cm), Paragraph("4. Comparison with competitor products", h1)]
    if not competitors or status.empty:
        story.append(Paragraph("There are not enough competitor comments to make a comparison.", body))
    else:
        rows = [["Area", "Your score", "Competitor score", "Your position"]]
        fills = []
        for i, r in enumerate(status.sort_values("gap", ascending=False).itertuples(index=False), 1):
            rows.append([r.aspect, f"{(r.target_score + 1) * 50:.0f}", f"{(r.competitor_score + 1) * 50:.0f}", r.status])
            fills.append((3, i, {"Ahead": sage, "Behind": rose}.get(r.status, sand)))
        story += [Paragraph("Scores run from 0 (very unhappy) to 100 (very happy), based on what customers wrote "
                            "about each area. Competitor scores combine all selected competitors.", note),
                  table(rows, [width - 9 * cm, 3 * cm, 3 * cm, 3 * cm], fills)]

        plot = status.sort_values("gap")
        fig = Figure(figsize=(7, 0.24 * len(plot) + 0.9))
        ax = fig.subplots()
        y = np.arange(len(plot))
        ax.barh(y + 0.2, (plot["target_score"] + 1) * 50, height=0.38, label="Your product", color="#6C87A6")
        ax.barh(y - 0.2, (plot["competitor_score"] + 1) * 50, height=0.38, label="Competitors", color="#CBBBA0")
        ax.set_yticks(y)
        ax.set_yticklabels(plot["aspect"], fontsize=8)
        ax.set_xlim(0, 100)
        ax.tick_params(axis="x", labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout()
        picture = io.BytesIO()
        fig.savefig(picture, format="png", dpi=180)
        picture.seek(0)
        w, h = fig.get_size_inches()
        story += [Spacer(1, 8), KeepTogether([Image(picture, width=width, height=width * h / w)])]

        grid = competitor_breakdown(aspects, comparison, target, competitors, group_by, min_mentions)
        colour = {"You lead": sage, "They lead": rose, "On par": sand}
        names = list(grid.columns)
        for start in range(0, len(names), 4):
            part = names[start:start + 4]
            rows, fills = [["Area"] + [str(n) for n in part]], []
            for i, (aspect, values) in enumerate(grid[part].iterrows(), 1):
                rows.append([aspect] + list(values))
                fills += [(j, i, colour[v]) for j, v in enumerate(values, 1) if v in colour]
            story += [CondPageBreak(5 * cm), Spacer(1, 10), Paragraph("<b>Position against each competitor</b>", body),
                      table(rows, [4.6 * cm] + [(width - 4.6 * cm) / len(part)] * len(part), fills)]

    # ---- 5. recommendations
    story += [CondPageBreak(5 * cm), Paragraph("5. Recommended product changes", h1)]
    if changes.empty:
        story.append(Paragraph("No urgent product change is indicated by the reviews analysed.", body))
    else:
        rows, fills = [["No.", "Priority", "Area", "Recommended change", "Why"]], []
        stats = comparison.set_index("aspect")
        for i, r in enumerate(changes.itertuples(index=False), 1):
            s = stats.loc[r.aspect]
            why = f"{s['target_pct_negative']:.0%} of comments are negative"
            gap = reliable_comparison(comparison).set_index("aspect").loc[r.aspect, "gap"]
            if pd.notna(gap) and gap <= -PARITY:
                why += "; competitors do better"
            elif pd.notna(gap) and gap >= PARITY:
                why += ", although you are ahead of competitors"
            rows.append([str(i), r.priority, r.aspect, r.recommendation, why + "."])
            fills.append((1, i, rose if r.priority == "High" else sand))
        story.append(table(rows, [1 * cm, 1.8 * cm, 3.2 * cm, width - 10.2 * cm, 4.2 * cm], fills))

    if len(strengths):
        story += [CondPageBreak(4 * cm), Paragraph("6. Strengths to keep and promote", h1)]
        story += [Paragraph(f"<b>{esc(r.aspect)}:</b> customers rate this better than the competitor products. "
                            "Keep the quality and highlight it in marketing.", body, bulletText="•")
                  for r in strengths.itertuples(index=False)]

    def page_frame(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(navy)
        canvas.rect(0, A4[1] - 0.45 * cm, A4[0], 0.45 * cm, stroke=0, fill=1)
        canvas.setStrokeColor(line)
        canvas.line(2 * cm, 1.5 * cm, A4[0] - 2 * cm, 1.5 * cm)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.drawString(2 * cm, 1.05 * cm, "ReviewLens  |  Customer Review Analysis")
        canvas.drawRightString(A4[0] - 2 * cm, 1.05 * cm, f"Page {doc.page}")
        canvas.restoreState()

    out = io.BytesIO()
    SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                      bottomMargin=2 * cm, title=f"Customer Review Analysis - {target}",
                      author="ReviewLens").build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    return out.getvalue()
