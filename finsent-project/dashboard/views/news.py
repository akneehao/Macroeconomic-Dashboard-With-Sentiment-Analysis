"""News sentiment: recent headlines by topic, scored with FinBERT."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from macrodesk import chrome, insights, sentiment, settings, stance, ui
from macrodesk.config import NEWS_TOPICS, TOPICS_BY_KEY

chrome.page_header("News & Sentiment", "The News Flow",
                   "The latest financial headlines, read by FinBERT: which way the news is leaning, topic by topic. "
                   "Net score is P(positive) − P(negative), from −1 to +1.")

models = sentiment.available_models()
keys = st.pills("Topics", [t.key for t in NEWS_TOPICS], selection_mode="multi",
                default=["global", "fed", "china", "singapore", "energy"],
                format_func=lambda k: TOPICS_BY_KEY[k].label, wrap=True) or ["global"]
f1, f2, f3 = st.columns([3, 1, 2])
custom = f1.text_input("Track your own query (optional)", placeholder='e.g. "Singapore REITs" or OPEC+ output')
days = f2.selectbox("Look-back", [1, 3, 7, 14], index=2, format_func=lambda d: f"{d} days")
default_model = settings.sentiment_model()
model = f3.selectbox("Model", list(models), format_func=lambda m: models[m],
                     index=list(models).index(default_model) if default_model in models else 0)
limit = 7 if custom.strip() else 8          # at most 8 series, so every topic keeps its own colour
if len(keys) > limit:
    st.caption(f"Showing the first {limit} topics" + (" plus your query" if custom.strip() else "")
               + ", so each line keeps its own colour.")
    keys = keys[:limit]

frames, errors = [], {}
with st.spinner("Fetching headlines and scoring them with FinBERT (the first run downloads the model, ~440 MB)..."):
    try:
        for key in keys:
            df, errs = insights.topic(key, days=days, model_ref=model)
            frames.append(df)
            errors.update({f"{TOPICS_BY_KEY[key].label}: {k}": v for k, v in errs.items()})
        if custom.strip():
            df, errs = insights.news(custom.strip(), days=days, model_ref=model)
            frames.append(df.assign(topic=f'"{custom.strip()}"'))
            errors.update({f"{custom}: {k}": v for k, v in errs.items()})
    except Exception as err:
        st.error(f"Couldn't score headlines ({type(err).__name__}: {err}).")
        st.stop()
ui.source_errors(errors)
news = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
if news.empty:
    st.info("No headlines found. Try more topics or a longer look-back.")
    st.stop()

topic_order = list(dict.fromkeys(news["topic"]))
colors = ui.color_map(topic_order)

# ------------------------------------------------------------------ topic tiles
summary = (news.groupby("topic", sort=False)
           .agg(net=("finbert_score", "mean"), n=("title", "size"),
                pos=("finbert", lambda s: (s == "positive").mean()), neg=("finbert", lambda s: (s == "negative").mean()))
           .reindex(topic_order))
cols = st.columns(min(len(summary), 6))
for k, (topic, row) in enumerate(summary.iterrows()):
    with cols[k % len(cols)]:
        st.metric(topic, f"{row['net']:+.2f}", f"{int(row['n'])} headlines", delta_color="off", delta_arrow="off",
                  border=True, help=f"Mean net score. {row['pos']:.0%} of headlines positive, {row['neg']:.0%} negative.")

# ------------------------------------------------------------------ charts
left, right = st.columns(2)
with left:
    st.markdown("**Net sentiment by topic**")
    ui.show(ui.ranked_bars(summary.index, summary["net"], x_title="Mean net score"))
with right:
    st.markdown("**Label mix**")
    mix = news.groupby("topic", sort=False)["finbert"].value_counts(normalize=True).unstack(fill_value=0)
    mix = mix.reindex(index=topic_order, columns=["negative", "neutral", "positive"], fill_value=0)
    d = ui.DIVERGING[ui.mode()]
    fig = go.Figure()
    for label, color in (("negative", d["neg"]), ("neutral", d["mid"]), ("positive", d["pos"])):
        fig.add_trace(go.Bar(y=mix.index, x=mix[label], name=label.title(), orientation="h",
                             marker=dict(color=color, line=dict(width=2, color=ui.surface())),
                             hovertemplate="%{y}: %{x:.0%} " + label + "<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.3, legend_traceorder="normal")   # legend in segment order
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    ui.show(ui.style(fig, height=max(220, 36 * len(mix) + 80), hover="closest"))

daily = insights.daily_net_sentiment(news)
if daily["day"].nunique() > 1:
    st.markdown("**Daily net sentiment**")
    wide = daily.pivot(index="day", columns="topic", values="net_score").reindex(columns=topic_order)
    fig = ui.lines(wide, height=320, colors=colors, end_labels=False)
    fig.update_traces(mode="lines+markers", marker=dict(size=8, line=dict(width=2, color=ui.surface())))
    ui.reference_line(fig, 0)
    ui.show(fig)
    ui.data_view(daily.sort_values(["day", "topic"], ascending=[False, True]), "Show daily scores")

# ------------------------------------------------------------------ headlines
st.subheader("Headlines")
c1, c2 = st.columns([1, 3])
label_filter = c1.segmented_control("Show", ["All", "Positive", "Negative", "Neutral"], default="All",
                                    wrap=True) or "All"
query = c2.text_input("Filter headlines", placeholder="word or phrase")
shown = news if label_filter == "All" else news[news["finbert"] == label_filter.lower()]
if query:
    shown = shown[shown["title"].str.contains(query, case=False, regex=False)]
shown = shown.sort_values("published", ascending=False)
table = shown.assign(published=shown["published"].dt.strftime("%Y-%m-%d %H:%M"))[
    ["published", "topic", "title", "source", "finbert", "finbert_score", "link"]]
st.dataframe(
    table.style.map(ui.diverging_cells(cap=1.0), subset=["finbert_score"]).format({"finbert_score": "{:+.2f}"}),
    hide_index=True, width="stretch", height=480,
    column_config={"published": "Published (UTC)", "topic": "Topic", "title": st.column_config.TextColumn("Headline", width="large"),
                   "source": "Source", "finbert": "FinBERT", "finbert_score": "Net score",
                   "link": st.column_config.LinkColumn("Link", display_text="open")})

# ------------------------------------------------------------------ try the model
with st.expander("Score your own text with FinBERT", icon=":material/science:"):
    text = st.text_area("Sentences, headlines or a paragraph", height=140,
                        placeholder="Operating profit rose to EUR 13.1 mn from EUR 8.7 mn a year earlier.")
    if text.strip():
        parts = stance.split_sentences(text) or [text.strip()]
        scored = sentiment.score_texts(parts, model)
        st.dataframe(scored.style.map(ui.diverging_cells(cap=1.0), subset=["score"])
                     .format({c: "{:.3f}" for c in ("negative", "neutral", "positive")} | {"score": "{:+.2f}"}),
                     hide_index=True, width="stretch", column_config={"score": "Net score"})
        agg = sentiment.summarize(scored)
        st.markdown(f"Overall: **{agg['net_score']:+.2f}** across {agg['n']} sentence(s).")
    st.caption("FinBERT reads tone the way financial news annotators would (good or bad news for the company or "
               "market). It doesn't measure monetary stance: 'Fed signals more hikes' can score positive. Use the "
               "Stance lab on the Central Bank Tracker for that.")
