"""
ReviewLens - Streamlit web app
Run with:  streamlit run app.py
The company uploads review CSV files; this app runs analysis.py on them and shows the results.
"""
import html
import importlib
import io
import os
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A

_analysis_mtime = os.path.getmtime(A.__file__) if getattr(A, "__file__", None) else None
if not hasattr(A, "assign_categories") or (
    _analysis_mtime is not None and getattr(A, "_loaded_mtime", _analysis_mtime) != _analysis_mtime
):
    importlib.invalidate_caches()
    A = importlib.reload(A)
if _analysis_mtime is not None:
    A._loaded_mtime = _analysis_mtime

st.set_page_config(page_title="ReviewLens", layout="wide")

SAMPLE_PATH = os.path.join(os.path.dirname(__file__), "data", "raw_reviews.csv")

# Soft, low-saturation colours only
SLATE, SAND, SAGE, ROSE, GREY, INK = "#6C87A6", "#CBBBA0", "#8FAF9A", "#C99A94", "#C3C9D1", "#27303B"
SENT_COLORS = {"Positive": SAGE, "Neutral": GREY, "Negative": ROSE}

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem;}
.rl-header {background:#FFFFFF; border:1px solid #DDE2E9; border-left:5px solid #6C87A6; border-radius:10px;
            padding:20px 26px; margin-bottom:18px;}
.rl-header h1 {margin:0; padding:0; font-size:1.7rem; color:#2F4157;}
.rl-header p {margin:4px 0 0 0; color:#6B7785;}
[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #DDE2E9; border-radius:10px; padding:14px 18px;}
[data-testid="stFileUploaderDropzone"] {background:#FFFFFF; border:1px dashed #BFC8D4;}
.rl-card {background:#FFFFFF; border:1px solid #DDE2E9; border-left:4px solid #C3C9D1; border-radius:8px;
          padding:12px 16px; margin-bottom:10px; color:#27303B;}
.rl-card small {color:#6B7785;}
.rl-good {border-left-color:#8FAF9A;} .rl-bad {border-left-color:#C99A94;} .rl-mid {border-left-color:#CBBBA0;}
.rl-tag {display:inline-block; font-size:0.75rem; border-radius:4px; padding:1px 8px; margin-right:8px;
         background:#EDF0F4; color:#47536A;}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
.rl-hero {display:flex; align-items:center; gap:22px; padding:28px 32px; margin-bottom:26px;
          background:linear-gradient(120deg,#E8EEF5 0%,#F4F1EA 100%); border:1px solid #DCE2EA;
          border-radius:18px; box-shadow:0 4px 14px rgba(47,65,87,0.07);}
.rl-logo {flex:0 0 64px; height:64px; border-radius:16px; background:#4A6785; color:#FFFFFF;
          display:flex; align-items:center; justify-content:center; font-size:1.35rem; font-weight:700;
          letter-spacing:1px;}
.rl-title {font-size:2.1rem; font-weight:700; color:#2F4157; line-height:1.15;}
.rl-sub {color:#5F6B7A; font-size:1rem; margin-top:4px;}
.rl-chips {margin-top:12px; display:flex; flex-wrap:wrap; gap:8px;}
.rl-chips span {background:#FFFFFF; border:1px solid #D5DDE7; color:#47536A; border-radius:20px;
                padding:3px 13px; font-size:0.8rem;}
@media (max-width:640px) {.rl-hero {padding:20px;} .rl-logo {display:none;} .rl-title {font-size:1.6rem;}}
</style>
<div class="rl-hero">
<div class="rl-logo">RL</div>
<div>
<div class="rl-title">ReviewLens</div>
<div class="rl-sub">Product review analysis: what customers love, what they dislike, how you compare, and what to change.</div>
<div class="rl-chips"><span>Customer opinions</span><span>Competitor comparison</span><span>Recommendations</span></div>
</div>
</div>
""", unsafe_allow_html=True)


def esc(text):
    return html.escape(str(text))


def card(content, tone=""):
    st.markdown(f'<div class="rl-card {tone}">{content}</div>', unsafe_allow_html=True)


def show(fig, height=420):
    fig.update_layout(height=height, template="plotly_white", paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
                      font=dict(color=INK), margin=dict(l=10, r=20, t=50, b=40))
    try:
        st.plotly_chart(fig, width="stretch", theme=None)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None)


def show_df(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


@st.cache_data(show_spinner=False)
def read_csv(file_bytes):
    return A.load_reviews(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def analyze(selected_rows, patterns=None):
    """Clean, score and tag only the products the user selected."""
    return A.run_full_analysis(selected_rows, patterns)


# ================================================================ STEP 1: UPLOAD
st.subheader("1. Upload review files")
st.caption("CSV files only. Use any one box or several. Each box accepts more than one file.")
SLOTS = [("own", "Your company's reviews", "Product name column is optional."),
         ("competitor", "Competitor reviews", "Product name column is optional."),
         ("mixed", "Mixed reviews (yours and competitors')", "Product name column is required.")]
uploads = []
for column, (role, label, hint) in zip(st.columns(3), SLOTS):
    with column:
        files = st.file_uploader(label, type=["csv"], accept_multiple_files=True, key=f"up_{role}", help=hint)
        st.caption(hint)
        uploads += [(role, f.name, f.getvalue()) for f in files or []]

if not uploads and os.path.exists(SAMPLE_PATH):
    if st.checkbox("Try it with the sample earbuds dataset"):
        with open(SAMPLE_PATH, "rb") as handle:
            uploads = [("mixed", "raw_reviews.csv", handle.read())]

if not uploads:
    st.info("Upload at least one file to continue.")
    with st.expander("What should a file contain?"):
        st.markdown("""
| Column | Needed? | Example |
|---|---|---|
| `review_text` (or `review`, `text`, `comment`) | Always | Sound is great but battery dies fast |
| `product_name` (or `product`) | Required in a mixed file | JBL T110BT |
| `brand`, `rating`, `review_date`, `platform` | Optional | JBL, 4, 2026-09-10, Amazon |
""")
    st.stop()

# ================================================================ STEP 2: CHECK FILES / NAME PRODUCTS
ROLE_NAMES = {"own": "Your company", "competitor": "Competitor", "mixed": "Mixed"}
frames, roles_of, waiting = [], [], []
st.subheader("2. Check your files")
for number, (role, name, content) in enumerate(uploads):
    label = f"**{name}** ({ROLE_NAMES[role]})"
    try:
        raw = read_csv(content)
        info = A.inspect_upload(raw)
        typed = None
        if info["text_col"] is not None and info["product_col"] is None and role != "mixed":
            owner = "your" if role == "own" else "the competitor's"
            typed = st.text_input(f"{name}: no product name column found. Which product are {owner} reviews about?",
                                  key=f"name_{number}_{role}_{name}_{len(content)}", placeholder="Type the product name")
            if not typed.strip():
                waiting.append(name)
                continue
        prepared = A.prepare_upload(raw, role, typed)
        if prepared.empty:
            raise ValueError("The file has no usable rows.")
    except Exception as err:
        st.error(f"{name} was not accepted. {err}")
        continue
    note = f"{label}: accepted, {len(prepared):,} rows, {prepared['product_name'].nunique()} product(s)."
    if info["unnamed_rows"]:
        note += f" {info['unnamed_rows']} rows without a product name were skipped."
    st.markdown(note)
    frames.append(prepared)
    roles_of += [role] * len(prepared)

if waiting:
    st.info("Enter the product name for: " + ", ".join(waiting))
    st.stop()
if not frames:
    st.stop()

data = A.combine_uploads(frames)
data_roles = pd.Series(roles_of, index=data.index)

# ================================================================ STEP 3: SELECT PRODUCTS
st.subheader("3. Choose what to analyse")
data["category"] = A.assign_categories(data)
product_table = data.groupby("product_name")["category"].first().reset_index()
with st.expander("Check or correct product categories", expanded=bool((data["category"] == "Not set").any())):
    st.caption("Double-click a category to change it.")
    edited = st.data_editor(product_table, hide_index=True, disabled=["product_name"],
                            column_config={"product_name": "Product", "category": "Category"},
                            key=f"categories_{hash(tuple(product_table['product_name']))}")
corrected = dict(zip(edited["product_name"], edited["category"].fillna("").astype(str).str.strip()))
data["category"] = data["product_name"].map(corrected).replace("", "Not set")

category_options = sorted(data["category"].unique())
category = st.selectbox("Product category", category_options,
                        index=0 if len(category_options) == 1 else None, placeholder="Select a category")
if category is None:
    st.info("Select a product category to continue.")
    st.stop()
in_category = data["category"] == category
data, data_roles = data[in_category], data_roles[in_category]
level = st.radio("Compare by", ["Product", "Brand"], horizontal=True)
group_by = "product_name" if level == "Product" else "brand"
counts = data[group_by].value_counts()
own_names = set(data.loc[data_roles == "own", group_by])
rival_names = set(data.loc[data_roles == "competitor", group_by])
mixed_names = set(data.loc[data_roles == "mixed", group_by])
both = own_names & rival_names
if both:
    st.error("These names appear in both your files and competitor files: "
             + ", ".join(sorted(map(str, both))) + ". Please correct the files or the names.")
    st.stop()


def with_count(name):
    return f"{name}  ({counts[name]:,} reviews)"


own_options = [n for n in counts.index if n in own_names or (n in mixed_names and n not in rival_names)]
left, right = st.columns(2)
with left:
    target = st.selectbox(f"Your {level.lower()}", own_options, index=0 if len(own_options) == 1 else None,
                          format_func=with_count, placeholder="Select one", key=f"target_{group_by}_{category}")
rival_options = [n for n in counts.index if n != target and n not in own_names]
with right:
    only_rival = [n for n in rival_options if n in rival_names]
    competitors = st.multiselect(f"Competitor {level.lower()}s", rival_options,
                                 default=only_rival if len(only_rival) == 1 else [],
                                 format_func=with_count, placeholder="Select competitors",
                                 key=f"rivals_{group_by}_{category}")

with st.expander("Analysis settings (optional)"):
    s1, s2, s3 = st.columns(3)
    min_mentions = s1.slider("Minimum comments needed per area", 3, 50, 15)
    neg_threshold = s2.slider("Pain point when negative share reaches", 0.10, 0.60, 0.30, 0.05)
    gap_threshold = s3.slider("Serious gap when behind competitors by", 0.05, 0.40, 0.10, 0.05)

if target is None:
    st.info("Select your product to continue.")
    st.stop()

patterns = None                                   # None = built-in earbud areas
if not re.search(r"ear|headphone|headset|buds|neckband", str(category), flags=re.IGNORECASE):
    chosen_rows = data[data[group_by].isin([target] + competitors)]
    suggested = pd.DataFrame(A.suggest_areas(chosen_rows), columns=["Area", "Words to look for"])
    suggested.insert(0, "Use", True)
    st.markdown("**Product areas found in these reviews**")
    st.caption("Check this list before analysing. Untick irrelevant rows, add your own in the empty bottom row, and put "
               "words with the same meaning in one row, separated by commas (for example: smell, fragrance). "
               "Price, delivery and support are always included.")
    edited_areas = st.data_editor(suggested, hide_index=True, num_rows="dynamic",
                                  key=f"areas_{category}_{target}_{'|'.join(map(str, competitors))}")
    wanted = edited_areas[edited_areas["Use"].fillna(True).astype(bool)].dropna(subset=["Area"]).copy()
    # an area added without any words searches for its own name
    typed = wanted["Words to look for"].fillna("").astype(str).str.strip()
    wanted["Words to look for"] = typed.where(typed != "", wanted["Area"].astype(str))
    patterns = A.build_patterns(list(zip(wanted["Area"], wanted["Words to look for"])))

signature = (group_by, target, tuple(competitors), tuple((r, n, len(c)) for r, n, c in uploads),
             tuple(sorted(data["product_name"].unique())))
signature += (str(patterns),)
if st.button("Analyse reviews", type="primary"):
    st.session_state["run"] = signature
if st.session_state.get("run") != signature:
    st.stop()

# ================================================================ ANALYSIS
selected = data[data[group_by].isin([target] + competitors)].reset_index(drop=True)
try:
    with st.spinner("Analysing the selected reviews..."):
        result = analyze(selected, patterns)
except Exception as err:
    st.error(f"Could not analyse these reviews: {err}")
    st.stop()
reviews, aspects, log = result["reviews"], result["aspects"], result["cleaning_log"]

sources = sorted(reviews["source_type"].unique())
if len(sources) > 1:
    chosen = st.multiselect("Review sources to include", sources, default=sources)
    reviews = reviews[reviews["source_type"].isin(chosen)]
    aspects = aspects[aspects["source_type"].isin(chosen)]

tgt = reviews[reviews[group_by] == target]
if tgt.empty:
    st.warning("There are no usable reviews for your product with these choices.")
    st.stop()
if len(tgt) < 30:
    st.warning(f"Only {len(tgt)} reviews for {target}. Treat the results as an early indication.")
competitors = [c for c in competitors if (reviews[group_by] == c).any()]

comparison = A.compare_with_competitors(aspects, reviews, target, competitors, group_by)
recs = A.generate_recommendations(A.reliable_comparison(comparison), min_mentions, neg_threshold, gap_threshold)
recs = A.generic_actions(recs)
loves, hates = A.loves_and_hates(aspects, reviews, target, group_by, min_mentions)

st.divider()
tab_over, tab_like, tab_comp, tab_rec, tab_dl = st.tabs(
    ["Overview", "Likes and dislikes", "Competitor comparison", "Recommendations", "Report and downloads"])

# ===== OVERVIEW
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews analysed", f"{len(tgt):,}")
    c2.metric("Average rating", f"{tgt['rating'].mean():.1f} / 5" if tgt["rating"].notna().any() else "n/a")
    c3.metric("Positive reviews", f"{(tgt['sentiment'] == 'Positive').mean():.0%}")
    c4.metric("Negative reviews", f"{(tgt['sentiment'] == 'Negative').mean():.0%}")

    pos_pct = (tgt["sentiment"] == "Positive").mean()
    neu_pct = (tgt["sentiment"] == "Neutral").mean()
    neg_pct = (tgt["sentiment"] == "Negative").mean()
    if pos_pct >= 0.60:
        verdict, tone = "largely positive", "rl-good"
    elif neg_pct >= 0.40:
        verdict, tone = "mostly negative", "rl-bad"
    else:
        verdict, tone = "mixed", "rl-mid"

    has_ratings = tgt["rating"].notna().any()
    summary_parts = [
        f"<b>Overall consumer review of {esc(target)}</b>",
        f"Consumer feedback is <b>{verdict}</b> across <b>{len(tgt):,}</b> reviews "
        f"({pos_pct:.0%} positive, {neu_pct:.0%} neutral, {neg_pct:.0%} negative"
        + (f", average rating <b>{tgt['rating'].mean():.1f} / 5</b>" if has_ratings else "") + ").",
    ]
    if not loves.empty:
        summary_parts.append(f"<small><b>Most praised:</b> {esc(', '.join(loves['aspect'].head(3)))}</small>")
    if not hates.empty:
        summary_parts.append(f"<small><b>Top complaints:</b> {esc(', '.join(hates['aspect'].head(3)))}</small>")
    card("<br>".join(summary_parts), tone)

    sent_counts = tgt["sentiment"].value_counts().reindex(list(SENT_COLORS), fill_value=0)
    sent_fig = go.Figure(go.Pie(
        labels=sent_counts.index.tolist(),
        values=sent_counts.values.tolist(),
        hole=0.55,
        marker=dict(colors=[SENT_COLORS[s] for s in sent_counts.index]),
        textinfo="percent+label",
        hovertemplate="%{label}: %{value:,} reviews (%{percent})<extra></extra>",
    ))
    sent_fig.update_layout(title=f"Consumer sentiment for {target}", showlegend=False)

    if has_ratings:
        star_counts = tgt["rating"].dropna().round().astype(int).value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        star_colors = [ROSE, ROSE, GREY, SAGE, SAGE]
        star_fig = go.Figure(go.Bar(
            x=[f"{s} ★" for s in star_counts.index],
            y=star_counts.values.tolist(),
            marker_color=star_colors,
            text=[f"{v:,}" for v in star_counts.values],
            textposition="outside",
            hovertemplate="%{x}: %{y:,} reviews<extra></extra>",
        ))
        star_fig.update_layout(title=f"Consumer star ratings for {target}", yaxis_title="Reviews")
        left, right = st.columns(2)
        with left:
            show(sent_fig, height=340)
        with right:
            show(star_fig, height=340)
    else:
        show(sent_fig, height=340)

    with st.expander(f"Browse consumer reviews for {target}"):
        review_cols = ["product_name", "platform", "rating", "sentiment", "review_text"]
        show_df(tgt[review_cols].head(200))

    dated = tgt.dropna(subset=["review_date"])
    if len(dated) >= 20:
        trend = dated.set_index("review_date").resample("QS")["sentiment_score"].agg(["mean", "size"])
        trend = trend[trend["size"] >= 3].reset_index()
        if len(trend) >= 2:
            fig = go.Figure(go.Scatter(x=trend["review_date"], y=trend["mean"], mode="lines+markers",
                                       line=dict(color=SLATE)))
            fig.update_layout(title="Customer opinion over time", yaxis_title="Opinion (-1 to +1)")
            show(fig, height=320)

    with st.expander("Data cleaning summary"):
        st.write(f"Rows selected: {log['rows_in']:,}. Removed as empty or too short: "
                 f"{log['removed_empty_or_too_short']:,}. Removed as duplicates: {log['removed_duplicates']:,}. "
                 f"Rows analysed: {log['rows_out']:,}.")

# ===== LIKES & DISLIKES
with tab_like:
    left, right = st.columns(2)
    for column, heading, frame, positive, share, tone in (
            (left, "What customers love", loves, True, "pct_positive", "rl-good"),
            (right, "What customers dislike", hates, False, "pct_negative", "rl-bad")):
        with column:
            st.markdown(f"#### {heading}")
            if frame.empty:
                st.caption("No area stands out clearly.")
            for r in frame.itertuples(index=False):
                quote = A.example_comment(aspects, target, r.aspect, positive, group_by)
                word = "positive" if positive else "negative"
                card(f"<b>{esc(r.aspect)}</b><br><small>{getattr(r, share):.0%} {word} out of "
                     f"{r.mentions:,} comments</small>" + (f"<br>&ldquo;{esc(quote)}&rdquo;" if quote else ""), tone)

    asp_t = aspects[aspects[group_by] == target]
    if asp_t.empty:
        st.info("No product areas were detected in these reviews.")
    else:
        summ = A.aspect_summary(asp_t, tgt, group_by=group_by)
        summ = summ[summ["mentions"] >= min_mentions].sort_values("mentions")
        if not summ.empty:
            fig = go.Figure()
            fig.add_bar(y=summ["aspect"], x=summ["pct_positive"], name="Positive", orientation="h", marker_color=SAGE)
            fig.add_bar(y=summ["aspect"], x=-summ["pct_negative"], name="Negative", orientation="h", marker_color=ROSE)
            fig.update_layout(barmode="relative", title="Positive and negative comments by area",
                              xaxis=dict(tickformat=".0%", title="Negative  |  Positive"))
            show(fig, height=160 + 32 * len(summ))

        l, r = st.columns(2)
        for column, label, colour, heading in ((l, "Positive", SAGE, "What customers praise"),
                                               (r, "Negative", ROSE, "What customers complain about")):
            found = asp_t[asp_t["label"] == label]["aspect"].value_counts().head(10).iloc[::-1]
            with column:
                if found.empty:
                    st.caption(f"{heading}: no comments found.")
                else:
                    fig = go.Figure(go.Bar(x=found.values, y=found.index.tolist(), orientation="h",
                                           marker_color=colour))
                    fig.update_layout(title=heading, xaxis_title="Number of comments")
                    show(fig, height=380)

        st.markdown("#### Read customer comments")
        pick = st.selectbox("Choose an area", asp_t["aspect"].value_counts().index.tolist())
        sub = asp_t[asp_t["aspect"] == pick]
        e1, e2 = st.columns(2)
        for column, heading, rows, tone in (
                (e1, "Positive", sub[sub["label"] == "Positive"].nlargest(5, "score"), "rl-good"),
                (e2, "Negative", sub[sub["label"] == "Negative"].nsmallest(5, "score"), "rl-bad")):
            with column:
                st.markdown(f"**{heading}**")
                if rows.empty:
                    st.caption("No comments.")
                for sentence in rows["sentence"]:
                    card(esc(sentence), tone)

# ===== COMPETITORS
with tab_comp:
    status = A.comparison_status(comparison, min_mentions)
    if not competitors:
        st.info("Select at least one competitor in step 3 to see a comparison.")
    elif status.empty:
        st.info("Not enough comments to compare. Lower the minimum in Analysis settings.")
    else:
        l, r = st.columns(2)
        for column, heading, rows, tone in (
                (l, "Where you are ahead", status[status["status"] == "Ahead"].iloc[::-1], "rl-good"),
                (r, "Where competitors are ahead", status[status["status"] == "Behind"], "rl-bad")):
            with column:
                st.markdown(f"#### {heading}")
                if rows.empty:
                    st.caption("No clear difference found.")
                for row in rows.itertuples(index=False):
                    card(f"<b>{esc(row.aspect)}</b><br><small>Your score {(row.target_score + 1) * 50:.0f}, "
                         f"competitors {(row.competitor_score + 1) * 50:.0f} (out of 100)</small>", tone)

        plot = status.sort_values("gap")
        fig = go.Figure()
        fig.add_bar(y=plot["aspect"], x=(plot["target_score"] + 1) * 50, name=str(target), orientation="h",
                    marker_color=SLATE)
        fig.add_bar(y=plot["aspect"], x=(plot["competitor_score"] + 1) * 50, name="Competitors", orientation="h",
                    marker_color=SAND)
        fig.update_layout(barmode="group", title="Customer score by area (0 to 100)", xaxis_range=[0, 100])
        show(fig, height=180 + 45 * len(plot))

        st.markdown("#### Position against each competitor")
        grid = A.competitor_breakdown(aspects, comparison, target, competitors, group_by, min_mentions)
        grid.columns = [str(c) for c in grid.columns]
        show_df(grid.rename_axis("Area").reset_index())

# ===== RECOMMENDATIONS
with tab_rec:
    st.caption("High: a frequent complaint where competitors are clearly better. Medium: one of the two. "
               "Strength: an area where you lead.")
    if recs.empty:
        st.info("Not enough comments to make recommendations. Lower the minimum in Analysis settings.")
    else:
        for priority, heading, tone in (("High", "Change first", "rl-bad"), ("Medium", "Improve", "rl-mid"),
                                        ("Strength", "Keep and promote", "rl-good"), ("Maintain", "Monitor", "")):
            block = recs[recs["priority"] == priority]
            if block.empty:
                continue
            st.markdown(f"#### {heading}")
            for r in block.itertuples(index=False):
                card(f'<span class="rl-tag">{priority}</span><b>{esc(r.aspect)}</b><br>{esc(r.recommendation)}'
                     f"<br><small>{esc(r.evidence)}</small>", tone)

# ===== REPORT & DOWNLOADS
with tab_dl:
    st.markdown("#### Business report")
    st.caption("A PDF with what customers love and dislike, the competitor comparison and recommended changes.")
    report_key = (signature, min_mentions, neg_threshold, gap_threshold, len(reviews))
    if st.button("Prepare PDF report"):
        with st.spinner("Preparing the report..."):
            st.session_state["pdf"] = (report_key, A.build_pdf_report(
                reviews, aspects, comparison, recs, target, competitors, group_by, min_mentions))
    saved = st.session_state.get("pdf")
    if saved and saved[0] == report_key:
        st.download_button("Download PDF report", saved[1], file_name="Review_Analysis_Report.pdf",
                           mime="application/pdf")

    st.markdown("#### Data files")
    d1, d2 = st.columns(2)
    export = reviews.drop(columns=["confidence_score", "sentiment_score"])
    d1.download_button("Download analysed reviews (CSV)", export.to_csv(index=False).encode("utf-8"),
                       file_name="analyzed_reviews.csv", mime="text/csv")
    d2.download_button("Download recommendations (CSV)",
                       recs.drop(columns=["impact_score"], errors="ignore").to_csv(index=False).encode("utf-8"),
                       file_name="recommendations.csv", mime="text/csv", disabled=recs.empty)
