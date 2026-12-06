"""FinBERT Study: the research behind the dashboard's sentiment model (results from results_main/)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from macrodesk import PROJECT_ROOT, chrome, ui
from macrodesk.config import LOCAL_MODEL_SUBDIR
from macrodesk.sentiment import available_models, local_model_dir

RESULTS = PROJECT_ROOT / "results_main"
FIGURES = PROJECT_ROOT / "figures_main"
NAMES = {"bert": "BERT (general English)", "finbert": "FinBERT (financial text)", "tfidf": "TF-IDF + logistic regression"}

chrome.page_header("Research", "The FinBERT Study",
                   "SC4001 group project: when only a few hundred labelled sentences are available, how much does "
                   "pretraining on financial text help?")


@st.cache_data
def load(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


summary, paired, tests = load("summary_table.csv"), load("paired_comparison.csv"), load("all_tests.csv")
saved, leakage = load("labels_saved.csv"), load("leakage_check.csv")
if summary is None:
    st.warning(f"No results found in {RESULTS}. Run the experiments first (see the project README).")
    st.stop()

st.markdown(
    "Two BERT-base models with the same size, head, training sentences and schedule, differing only in what they "
    "read before fine-tuning: **BERT** (Wikipedia and books) and **FinBERT** (`yiyanghkust/finbert-pretrain`, 4.9B "
    "tokens of filings, earnings calls and analyst reports). Each was fine-tuned on Financial PhraseBank with 50 to "
    "3,384 labelled sentences, 10 seeds per setting, and scored on a fixed 968-sentence test set.")


def cell(model, budget, col="macro_f1_mean"):
    row = summary[(summary["model"] == model) & (summary["budget"].astype(str) == budget)]
    return float(row[col].iloc[0]) if len(row) else None


k = st.columns(4)
# Neutral delta colour: neither difference is statistically significant (see below).
k[0].metric("FinBERT, 200 labels", ui.fmt(cell("finbert", "200"), 3),
            f"{cell('finbert', '200') - cell('bert', '200'):+.3f} vs BERT", delta_color="off", border=True,
            help="Macro-F1, mean of 10 seeds")
k[1].metric("FinBERT, all 3,384 labels", ui.fmt(cell("finbert", "all"), 3),
            f"{cell('finbert', 'all') - cell('bert', 'all'):+.3f} vs BERT", delta_color="off", border=True)
k[2].metric("TF-IDF baseline, all labels", ui.fmt(cell("tfidf", "all"), 3), border=True,
            help="Non-neural reference, C tuned on validation")
at_200 = saved[saved["finbert_budget"].astype(str) == "200"] if saved is not None else pd.DataFrame()
if len(at_200):
    worth = at_200["bert_labels_needed"].iloc[0]
    k[3].metric("FinBERT@200 ≈ BERT with", f"~{worth:.0f} labels", border=True,
                help="Interpolated from BERT's learning curve (labels_saved.csv)")

# ------------------------------------------------------------------ learning curve
st.subheader("Learning curves")
fig = go.Figure()
colors = ui.color_map(list(NAMES))
for model, name in NAMES.items():
    part = summary[summary["model"] == model].sort_values("n_train")
    fig.add_trace(go.Scatter(
        x=part["n_train"], y=part["macro_f1_mean"], name=name, mode="lines+markers",
        line=dict(width=2, color=colors[model]), marker=dict(size=8, line=dict(width=2, color=ui.surface())),
        error_y=dict(type="data", array=part["macro_f1_std"], thickness=1.2, width=4, color=colors[model]),
        hovertemplate="%{x} labels: %{y:.3f} ± %{error_y.array:.3f}<extra>" + name + "</extra>"))
fig.update_xaxes(type="log", tickvals=[50, 100, 200, 400, 800, 3384], ticktext=["50", "100", "200", "400", "800", "all (3,384)"])
ui.show(ui.style(fig, height=400, x_title="Labelled training sentences (log scale)", y_title="Macro-F1 (test)",
                 hover="x unified"))
ui.data_view(summary.round(4), "Show the summary table")

# ------------------------------------------------------------------ paired comparison
st.subheader("Is FinBERT's lead real?")
if paired is not None:
    table = paired.copy()
    if tests is not None:
        main = tests[tests["test"] == "FinBERT - BERT, main runs"][["budget", "p_holm"]]
        table = table.merge(main.astype({"budget": str}), on="budget", how="left") if "budget" in main else table
    table = table.rename(columns={"budget": "Labels", "mean_diff": "FinBERT − BERT", "ci95_low": "95% CI low",
                                  "ci95_high": "95% CI high", "finbert_wins": "FinBERT wins (of 10)",
                                  "p_value_paired_t": "p (paired t)", "p_holm": "p (Holm-adjusted)"})
    st.dataframe(table.drop(columns=["pairs", "std_diff"], errors="ignore").round(4), hide_index=True, width="stretch")
    st.markdown(
        "FinBERT leads by 2–4 points of macro-F1 at 50–200 labels and the two models are level from 400 labels, "
        "but every 95% interval includes zero and no difference survives the Holm correction for the 24 tests run, "
        "so the study reports the small-budget lead as **suggestive, not significant**. Most mistakes of both "
        "models fall on sentences where the human annotators disagreed too.")

figs = [("accuracy_by_agreement.png", "Accuracy by annotator agreement"),
        ("confusion_finbert_n200.png", "FinBERT, 200 labels"), ("confusion_bert_n200.png", "BERT, 200 labels")]
cols = st.columns(3)
for col, (fname, caption) in zip(cols, figs):
    if (FIGURES / fname).exists():
        col.image(str(FIGURES / fname), caption=caption, width="stretch")

# ------------------------------------------------------------------ from research to dashboard
st.subheader("How the dashboard uses FinBERT")
if leakage is not None:
    lk = leakage.iloc[0]
    st.markdown(
        f"The News Sentiment page uses **ProsusAI/finbert** by default: it is fine-tuned on Financial PhraseBank and "
        f"ready to use. That is also why it isn't one of the compared models: with no training on our split it scores "
        f"**{lk['test_macro_f1']:.3f}** macro-F1 on our test set ({lk['test_acc_agree100']:.1%} where annotators "
        f"agreed), above every model we trained, because it has already seen these sentences. Fine for scoring live "
        f"news, not as a benchmark.")
st.markdown("To score news with **your own model** from this study instead, train it once with `--save_model`; it then "
            "appears in the model picker on the News Sentiment page:")
st.code(f"python src/train.py --model finbert --lr 5e-5 --n_labels all --seed 0 --results_dir results_main "
        f"--save_model {LOCAL_MODEL_SUBDIR}", language="bash")
if (local_model_dir() / "finsent_head.pt").exists():
    st.success(f"Found your model in `{LOCAL_MODEL_SUBDIR}`: " + next(iter(available_models().values())))
st.caption("FinBERT judges whether a sentence is good or bad news for the company or market it mentions. Monetary "
           "stance (hawkish/dovish) is a different question, so the Central Bank Tracker scores it separately.")
