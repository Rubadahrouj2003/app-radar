
"""App Radar | رصد: Early Warning & Competitor Intelligence for Mobile Apps.

Live Google Play search -> competitor reviews -> ML (Recall-based) -> Gemini executive report.
Run locally: streamlit run app.py
"""
import html
from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from src.features import (build_features, clean_text, keyword_categories, problem_breakdown,
                          single_review_features)
from src.modeling import check_data, feature_importance, numeric_importance, train_and_compare
from src.report import (get_api_key, gemini_report, radar_insights, summary_table, triage_action)
from src.scraper import fetch_reviews, search_apps

st.set_page_config(page_title="App Radar | رصد", page_icon="📡", layout="wide")

INK, INDIGO, AMBER, SLATE = "#0B1F3A", "#2F3FBF", "#F2A900", "#9AA7BF"

# ---------------- Look & feel ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Readex+Pro:wght@400;500;600;700&display=swap');
h1, h2, h3, h4, p, label, li, textarea, input {font-family: 'Readex Pro', sans-serif;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 4.5rem; max-width: 1250px;}

.hero {display:flex; align-items:center; justify-content:space-between; gap:1.5rem;
       background: linear-gradient(115deg, #0B1F3A 0%, #1E3A8A 100%); color:#fff;
       padding: 1.4rem 2rem; border-radius: 20px; margin-bottom: 1rem;}
.hero h1 {margin:0; padding:0; font-size:2rem; color:#fff; font-weight:700; letter-spacing:-.02em;}
.hero h1 small {color:#F2A900; font-weight:500; font-size:1.25rem; margin-inline-start:.6rem;}
.hero p {margin:.4rem 0 0 0; color:#C9D3F0; font-size:1rem; max-width:640px;}
.radar {flex:none; width:96px; height:96px; border-radius:50%; position:relative; overflow:hidden;
        border:2px solid rgba(255,255,255,.35);
        background: radial-gradient(circle, transparent 0 24%, rgba(255,255,255,.22) 25% 26%,
                    transparent 27% 50%, rgba(255,255,255,.22) 51% 52%, transparent 53%),
                    rgba(255,255,255,.05);}
.radar .sweep {position:absolute; inset:0; border-radius:50%; animation: spin 4s linear infinite;
        background: conic-gradient(from 0deg, rgba(242,169,0,0) 0deg, rgba(242,169,0,.8) 75deg, transparent 76deg);}
.radar .blip {position:absolute; width:8px; height:8px; border-radius:50%; background:#F2A900;
        top:26px; left:62px; box-shadow:0 0 8px #F2A900;}
@keyframes spin {to {transform: rotate(360deg);}}

.steps {display:flex; gap:.6rem; margin:.2rem 0 1.2rem 0; flex-wrap:wrap;}
.step {flex:1; min-width:170px; border-radius:12px; padding:.55rem .9rem; font-weight:600;
       font-size:.92rem; border:1px solid #D6DCF0; background:#fff; color:#6B7A99;}
.step.done {background:#E8F5EE; border-color:#B7E0C8; color:#1F7A4D;}
.step.active {background:#FFF6DD; border-color:#F2A900; color:#8A5B00;}

div[data-testid="stMetric"] {background:#fff; border:1px solid #D6DCF0; border-radius:14px;
                             padding:.8rem 1rem;}
div[data-testid="stTabs"] button {font-size:1rem; font-weight:600;}
.stButton > button, .stDownloadButton > button {border-radius:10px; font-weight:600;}

.chip {display:inline-block; background:#E9EDF9; color:#2F3FBF; border-radius:999px;
       padding:.2rem .8rem; font-size:.86rem; font-weight:600;}
.insight {border-radius:12px; padding:.7rem 1rem; margin:.35rem 0; font-size:.95rem; border-inline-start:5px solid;}
.insight.bad {background:#FDECEC; border-color:#E5484D; color:#7A1F23;}
.insight.good {background:#E8F5EE; border-color:#2E9E6B; color:#14573A;}
.insight.info {background:#EAF0FF; border-color:#2F3FBF; color:#1B2A7A;}

.gauge {height:16px; background:#E3E8F5; border-radius:999px; overflow:hidden; margin:.4rem 0 .8rem 0;}
.gauge > div {height:100%; border-radius:999px;}
.badge {display:inline-block; color:#fff; font-weight:700; border-radius:999px; padding:.25rem 1rem;}
</style>
<div class="hero">
  <div>
    <h1>App Radar <small>رصد</small></h1>
    <p>Early warning &amp; competitor intelligence for mobile apps: live Google Play reviews,
       machine learning and an AI executive report.</p>
  </div>
  <div class="radar"><div class="sweep"></div><div class="blip"></div></div>
</div>
""", unsafe_allow_html=True)

# ---------------- Session state ----------------
for key, default in {"main_app": None, "competitors": {}, "main_results": [], "comp_results": [],
                     "data": None, "results": None, "report": None, "report_source": None,
                     "main_name": None, "triage_text": ""}.items():
    st.session_state.setdefault(key, default)


def render_stepper(slot):
    ss = st.session_state
    ready_ = ss["main_app"] is not None and 2 <= len(ss["competitors"]) <= 4
    done = [ready_, ss["data"] is not None, ss["report"] is not None]
    labels = ["1 · Choose apps", "2 · Run analysis", "3 · Read insights & report"]
    active = next((i for i, d in enumerate(done) if not d), None)
    cls = ["done" if d else ("active" if i == active else "") for i, d in enumerate(done)]
    slot.markdown("<div class='steps'>" + "".join(
        f"<div class='step {c}'>{'✓ ' if d else ''}{l}</div>" for c, d, l in zip(cls, done, labels))
        + "</div>", unsafe_allow_html=True)


stepper_slot = st.empty()
render_stepper(stepper_slot)


# ---------------- Cached helpers (failures are never cached) ----------------
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_search(query, lang, country):
    res = search_apps(query, lang=lang, country=country, n_hits=10)
    if not res:
        raise LookupError("no results")  # exceptions are not cached -> retried next time
    return res


def cached_search(query, lang, country):
    try:
        return _cached_search(query, lang, country)
    except Exception:
        return []


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_reviews(app_id, app_name, count, lang, country):
    df = fetch_reviews(app_id, app_name, count=count, lang=lang, country=country)
    if df.empty:
        raise LookupError("no reviews")
    return df


def cached_reviews(app_id, app_name, count, lang, country):
    try:
        return _cached_reviews(app_id, app_name, count, lang, country)
    except Exception:
        return pd.DataFrame()


def app_label(a):
    stars = f" ★{a['score']:.1f}" if a.get("score") else ""
    dev = f" — {a['developer']}" if a.get("developer") else ""
    return f"{a['title']}{dev}{stars}"


def compare_chart(df, col, main, fmt):
    """Horizontal bars: our app highlighted in amber, competitors in slate."""
    d = df.reset_index().rename(columns={df.index.name or "index": "app", col: "value"})
    d["role"] = ["Our app" if a == main else "Competitor" for a in d["app"]]
    base = alt.Chart(d).encode(
        y=alt.Y("app:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X("value:Q", title=None),
        color=alt.Color("role:N", legend=None,
                        scale=alt.Scale(domain=["Our app", "Competitor"], range=[AMBER, SLATE])),
        tooltip=["app:N", alt.Tooltip("value:Q", format=fmt)])
    bars = base.mark_bar(cornerRadiusEnd=6, size=24)
    labels = base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text("value:Q", format=fmt))
    st.altair_chart((bars + labels).properties(height=max(90, 52 * len(d))),
                    use_container_width=True)


# ---------------- Sidebar settings ----------------
st.sidebar.header(":material/tune: Settings")
LANGS = {"English": "en", "Arabic": "ar"}
COUNTRIES = {"Palestine": "ps", "Jordan": "jo", "Saudi Arabia": "sa", "UAE": "ae", "Egypt": "eg",
             "Kuwait": "kw", "Qatar": "qa", "Bahrain": "bh", "Oman": "om", "Lebanon": "lb",
             "Iraq": "iq", "Morocco": "ma", "United States": "us", "United Kingdom": "gb"}
lang = LANGS[st.sidebar.selectbox("Review language", list(LANGS))]
country = COUNTRIES[st.sidebar.selectbox("Store country", list(COUNTRIES))]
n_reviews = st.sidebar.slider("Reviews per app", 100, 1000, 300, step=50)
st.sidebar.info("Tip: if a country returns nothing, try Jordan or Saudi Arabia with Arabic.",
                icon=":material/lightbulb:")
if st.sidebar.button("Start a new analysis", icon=":material/restart_alt:", use_container_width=True):
    for k in ["main_app", "data", "results", "report", "report_source", "main_name"]:
        st.session_state[k] = None
    st.session_state["competitors"] = {}
    st.session_state["main_results"] = []
    st.session_state["comp_results"] = []
    st.session_state["triage_text"] = ""
    st.rerun()

# ---------------- Step 1: search & select ----------------
st.header(":material/travel_explore: Pick your app and its rivals")
col_main, col_comp = st.columns(2, gap="large")

with col_main:
    with st.container(border=True):
        st.subheader(":material/flag: Our app")
        q_main = st.text_input("App name", placeholder="e.g. Bank of Palestine", key="q_main")
        if st.button("Search", key="btn_main", icon=":material/search:"):
            with st.spinner("Searching Google Play..."):
                st.session_state["main_results"] = cached_search(q_main, lang, country)
            if not st.session_state["main_results"]:
                st.warning("No apps found. Try another name or change the country.")
        if st.session_state["main_results"]:
            options = st.session_state["main_results"]
            idx = st.selectbox("Choose our app", range(len(options)),
                               format_func=lambda i: app_label(options[i]))
            if st.button("Set as our app", icon=":material/check_circle:"):
                st.session_state["main_app"] = options[idx]
                st.session_state["competitors"].pop(options[idx]["appId"], None)
        if st.session_state["main_app"]:
            m = st.session_state["main_app"]
            i1, i2 = st.columns([1, 6], vertical_alignment="center")
            if m.get("icon"):
                i1.image(m["icon"], width=48)
            i2.markdown(f"**{html.escape(m['title'])}**  \n<span class='chip'>our app</span>",
                        unsafe_allow_html=True)

with col_comp:
    with st.container(border=True):
        st.subheader(":material/swords: Competitors (2 to 4)")
        q_comp = st.text_input("Competitor name", placeholder="e.g. Reflect, PalPay", key="q_comp")
        if st.button("Search", key="btn_comp", icon=":material/search:"):
            with st.spinner("Searching Google Play..."):
                st.session_state["comp_results"] = cached_search(q_comp, lang, country)
            if not st.session_state["comp_results"]:
                st.warning("No apps found. Try another name or change the country.")
        if st.session_state["comp_results"]:
            options = st.session_state["comp_results"]
            picks = st.multiselect("Choose competitors", range(len(options)),
                                   format_func=lambda i: app_label(options[i]))
            if st.button("Add to competitors", icon=":material/add_circle:"):
                main_id = st.session_state["main_app"]["appId"] if st.session_state["main_app"] else None
                for i in picks:
                    a = options[i]
                    if a["appId"] != main_id:
                        st.session_state["competitors"][a["appId"]] = a
                if len(st.session_state["competitors"]) > 4:
                    st.session_state["competitors"] = dict(
                        list(st.session_state["competitors"].items())[:4])
                    st.warning("Maximum 4 competitors. Only the first 4 were kept.")
        for app_id, a in list(st.session_state["competitors"].items()):
            c0, c1, c2 = st.columns([1, 5, 1], vertical_alignment="center")
            if a.get("icon"):
                c0.image(a["icon"], width=40)
            c1.markdown(f"**{html.escape(a['title'])}**")
            if c2.button("", key=f"rm_{app_id}", icon=":material/close:", help="Remove"):
                st.session_state["competitors"].pop(app_id)
                st.rerun()

n_comp = len(st.session_state["competitors"])
ready = st.session_state["main_app"] is not None and 2 <= n_comp <= 4
render_stepper(stepper_slot)
if not ready:
    st.info("Select our app and 2–4 competitors, then run the analysis.", icon=":material/info:")

# ---------------- Step 2 & 3: scrape, features, train ----------------
if st.button("Run analysis", type="primary", icon=":material/radar:", disabled=not ready):
    apps = [st.session_state["main_app"]] + list(st.session_state["competitors"].values())
    frames, skipped, used_names, main_display = [], [], set(), None
    progress = st.progress(0.0, text="Collecting reviews...")
    for i, a in enumerate(apps, 1):
        progress.progress((i - 1) / len(apps), text=f"Collecting reviews: {a['title']}")
        name = a["title"]
        if name in used_names:  # two apps with the same display name
            name = f"{name} ({a['appId']})"
        used_names.add(name)
        if i == 1:
            main_display = name
        df_app = cached_reviews(a["appId"], name, n_reviews, lang, country)
        if df_app.empty:
            skipped.append(a["title"])
        else:
            frames.append(df_app)
    progress.progress(1.0, text="Done")
    progress.empty()
    if skipped:
        st.warning("No reviews found (in this language/country) for: " + ", ".join(skipped))
    if not frames:
        st.error("No reviews were collected. Try another language or country.")
        st.stop()
    if st.session_state["main_app"]["title"] in skipped:
        st.error("Our app has no reviews in this language/country, so the comparison cannot run. "
                 "Try another language or country.")
        st.stop()
    if len(frames) < 2:
        st.error("At least one competitor with reviews is needed. Try another language or country.")
        st.stop()

    data = build_features(pd.concat(frames, ignore_index=True))
    ok, msg = check_data(data)
    st.session_state["data"] = data
    st.session_state["report"] = None
    st.session_state["report_source"] = None
    st.session_state["main_name"] = main_display
    if ok:
        with st.spinner("Training and comparing models..."):
            st.session_state["results"] = train_and_compare(data)
        st.toast("Analysis complete", icon=":material/check_circle:")
    else:
        st.session_state["results"] = None
        st.error(msg)

# ---------------- Tabs ----------------
data = st.session_state["data"]
results = st.session_state["results"]
render_stepper(stepper_slot)
if data is None:
    st.stop()

main_name = st.session_state["main_name"]
summary = summary_table(data)
breakdown = problem_breakdown(data)

st.divider()
tab_dash, tab_data, tab_models, tab_triage, tab_report = st.tabs([
    ":material/monitoring: Dashboard", ":material/table_view: Data",
    ":material/psychology: Model benchmark", ":material/emergency: Live triage",
    ":material/description: Report & export"])

# ---------------- Tab: dashboard ----------------
with tab_dash:
    st.subheader("Our app vs competitors")
    ours = summary.loc[main_name] if main_name in summary.index else None
    comps = summary.drop(index=main_name, errors="ignore")
    if ours is not None:
        k1, k2, k3, k4 = st.columns(4)
        comp_rating = comps["Avg rating"].mean() if len(comps) else 0
        comp_crit = comps["Critical %"].mean() if len(comps) else 0
        k1.metric("Our avg rating", f"{ours['Avg rating']:.2f}",
                  f"{ours['Avg rating'] - comp_rating:+.2f} vs competitors")
        k2.metric("Our critical reviews", f"{ours['Critical %']:.1f}%",
                  f"{ours['Critical %'] - comp_crit:+.1f} pts vs competitors", delta_color="inverse")
        k3.metric("Our reviews analysed", int(ours["Reviews"]))
        rank = summary["Critical %"].rank(method="min").loc[main_name]
        k4.metric("Our rank (fewest complaints)", f"{int(rank)} of {len(summary)}")
        if ours["Critical %"] > comp_crit + 5:
            st.error("Early warning: our share of critical complaints is clearly higher than "
                     "competitors.", icon=":material/warning:")
        elif ours["Critical %"] < comp_crit - 5:
            st.success("We have fewer critical complaints than the competitors' average.",
                       icon=":material/check_circle:")
        else:
            st.info("Our critical complaint level is close to the competitors' average.",
                    icon=":material/info:")
        st.markdown("**Radar findings**")
        for kind, txt in radar_insights(summary, breakdown, main_name):
            st.markdown(f"<div class='insight {kind}'>{html.escape(txt)}</div>", unsafe_allow_html=True)
    st.dataframe(summary, use_container_width=True)
    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Average rating**")
        compare_chart(summary[["Avg rating"]], "Avg rating", main_name, ".2f")
    with d2:
        st.markdown("**Critical reviews (%)**")
        compare_chart(summary[["Critical %"]], "Critical %", main_name, ".1f")
    if not breakdown.empty:
        st.markdown("**Problem types in critical reviews (% of each app's critical reviews)**")
        st.dataframe(breakdown.style.format("{:.1f}").background_gradient(cmap="Blues", axis=None),
                     use_container_width=True)
    trend = data.dropna(subset=["at"]).copy()
    if not trend.empty:
        trend["date"] = trend["at"].dt.date
        daily = trend.pivot_table(index="date", columns="app_name", values="is_critical",
                                  aggfunc="mean") * 100
        st.markdown("**Daily critical review rate (%)**")
        st.line_chart(daily)
    st.markdown("**Most-liked complaints per app**")
    for app, g in data[data["is_critical"] == 1].groupby("app_name"):
        with st.expander(f"{app} ({len(g)} critical reviews)"):
            st.dataframe(g.sort_values("thumbs_up", ascending=False).head(5)[
                ["content", "score", "thumbs_up", "problem_types"]],
                hide_index=True, use_container_width=True)

# ---------------- Tab: data ----------------
with tab_data:
    st.subheader("Cleaned review data")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total reviews", len(data))
    c2.metric("Apps", data["app_name"].nunique())
    c3.metric("Critical reviews (≤ 2★)", f"{100 * data['is_critical'].mean():.1f}%")
    st.dataframe(data[["app_name", "content", "score", "thumbs_up", "text_length", "exclamation_count",
                       "critical_keyword_count", "hour", "problem_types", "is_critical"]],
                 height=400, use_container_width=True)

# ---------------- Tab: models ----------------
with tab_models:
    if results is None:
        st.warning("Models were not trained because the data is not enough. See the message above.")
    else:
        best = results["best"]
        st.subheader("Logistic Regression vs Random Forest")
        st.caption(f"Train: {results['n_train']} reviews | Test: {results['n_test']} reviews | "
                   "random_state=42")
        st.dataframe(results["table"].style.format("{:.3f}").highlight_max(axis=0, color="#FFE7A3"),
                     use_container_width=True)
        st.success(f"Selected model: **{best}** (highest Recall = "
                   f"{results['table'].loc[best, 'Recall']:.3f})", icon=":material/emoji_events:")
        st.info("Why Recall? Missing a critical complaint (a false negative) is more costly than "
                "checking a normal review by mistake. Recall measures how many of the real critical "
                "reviews we catch.", icon=":material/target:")
        m1, m2 = st.columns(2)
        for col, name in zip([m1, m2], results["models"]):
            with col:
                st.markdown(f"**Confusion matrix — {name}**")
                st.dataframe(results["matrices"][name].style.background_gradient(cmap="Blues", axis=None),
                             use_container_width=True)
        st.subheader("Most important features (selected model)")
        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**Top 15 features**")
            st.bar_chart(feature_importance(results["models"][best]), color=INDIGO)
        with f2:
            st.markdown("**Engineered numeric features**")
            st.bar_chart(numeric_importance(results["models"][best]), color=AMBER)

# ---------------- Tab: live triage ----------------
EXAMPLES = {
    "Payment failed": "I was charged twice and the payment still failed!! Where is my money?",
    "App crashes": "The app crashes every time I open it after the last update!!!",
    "Arabic complaint": "التطبيق يعلق كل ما أدفع وخصموا المبلغ!!",
    "Happy customer": "Great app, fast delivery and very easy to use. Thank you!",
}


def _fill_example(txt):
    st.session_state["triage_text"] = txt


with tab_triage:
    st.subheader("Test a new review")
    if results is None:
        st.warning("Train the models first (need more data).")
    else:
        st.caption("Try an example or write your own:")
        ex_cols = st.columns(len(EXAMPLES))
        for col, (label, txt) in zip(ex_cols, EXAMPLES.items()):
            col.button(label, key=f"ex_{label}", on_click=_fill_example, args=(txt,),
                       use_container_width=True)
        with st.form("triage_form"):
            text = st.text_area("Review text", key="triage_text",
                                placeholder="e.g. The app crashes every time I try to pay!!")
            t1, t2 = st.columns(2)
            likes = t1.number_input("Likes on the review", min_value=0, value=0)
            hour = t2.slider("Hour posted", 0, 23, datetime.now().hour)
            submitted = st.form_submit_button("Predict risk", icon=":material/bolt:", type="primary")
        if submitted:
            if not text.strip():
                st.warning("Please write a review first.")
            else:
                model = results["models"][results["best"]]
                row = single_review_features(text, likes, hour)
                prob = float(model.predict_proba(row)[0][1])
                cats = keyword_categories(clean_text(text))
                level, action, tips = triage_action(prob, cats)
                color = {"HIGH": "#E5484D", "MEDIUM": "#F2A900", "LOW": "#2E9E6B"}[level]
                r1, r2 = st.columns(2)
                with r1:
                    st.metric("Probability of a critical review", f"{prob:.1%}")
                    st.markdown(
                        f"<div class='gauge'><div style='width:{min(prob, 1.0) * 100:.0f}%;"
                        f"background:{color}'></div></div>"
                        f"<span class='badge' style='background:{color}'>Risk: {level}</span>",
                        unsafe_allow_html=True)
                    st.caption(f"Model used: {results['best']}")
                with r2:
                    with st.container(border=True):
                        st.markdown("**Recommended action**")
                        st.write(action)
                        for tip in tips:
                            st.write("• " + tip)
                        if cats:
                            st.write("**Detected problem types:** " + ", ".join(cats))

# ---------------- Tab: report & export ----------------
with tab_report:
    st.subheader("AI executive report")
    api_key = get_api_key(st.secrets if hasattr(st, "secrets") else None)
    if api_key:
        st.caption(":material/verified_user: Gemini API key found (stored safely in Secrets).")
    else:
        st.caption(":material/info: No GEMINI_API_KEY found — a rule-based report will be used.")
    rep_lang = st.radio("Report language", ["English", "Arabic"], horizontal=True)
    if st.button("Generate report", icon=":material/auto_awesome:", type="primary"):
        with st.spinner("Writing the report..."):
            text_rep, source = gemini_report(api_key, summary, breakdown, data, main_name, rep_lang)
        st.session_state["report"], st.session_state["report_source"] = text_rep, source
        render_stepper(stepper_slot)
    if st.session_state["report"]:
        st.caption(f"Source: {st.session_state['report_source']}")
        rep = st.session_state["report"]
        if st.session_state["report_source"] == "Rule engine":
            rep = rep.replace("\n", "  \n")  # keep line breaks in markdown
        with st.container(border=True):
            st.markdown(rep)

    st.subheader("Downloads")
    e1, e2 = st.columns(2)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    export_cols = ["app_name", "content", "clean_text", "score", "thumbs_up", "at", "text_length",
                   "word_count", "exclamation_count", "critical_keyword_count", "hour",
                   "problem_types", "is_critical"]
    e1.download_button("Cleaned data (CSV)", data[export_cols].to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"app_radar_data_{stamp}.csv", mime="text/csv",
                       icon=":material/download:", use_container_width=True)
    report_txt = st.session_state["report"] or "Generate the report first."
    header = (f"App Radar Executive Report\nOur app: {main_name}\nDate: {stamp}\n\n"
              f"{summary.to_string()}\n\n")
    e2.download_button("Executive report (TXT)", (header + report_txt).encode("utf-8"),
                       file_name=f"app_radar_report_{stamp}.txt", mime="text/plain",
                       icon=":material/download:", use_container_width=True,
                       disabled=st.session_state["report"] is None)
