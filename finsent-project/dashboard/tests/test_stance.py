import pytest

from macrodesk import stance

FOMC_HIKE = ("The Committee decided to raise the target range for the federal funds rate by 1/4 percentage "
             "point to 4 to 4-1/4 percent. Inflation remains elevated. The Committee will continue reducing "
             "its holdings of Treasury securities.")
FOMC_CUT = ("In light of the shift in the balance of risks, the Committee decided to lower the target range for "
            "the federal funds rate by 1/4 percentage point to 3-1/2 to 3-3/4 percent. Job gains have slowed, and "
            "the unemployment rate has edged up. Downside risks to employment have risen.")
HAWKISH_HOLD = ("The Committee decided to maintain the target range for the federal funds rate at 5-1/4 to 5-1/2 "
                "percent. The Committee does not expect it will be appropriate to reduce the target range until "
                "it has gained greater confidence that inflation is moving sustainably toward 2 percent.")


def test_hike_statement_is_hawkish_with_decision_and_size():
    r = stance.score_text(FOMC_HIKE)
    assert r["label"] == "Hawkish" and r["score"] > 0.5
    assert r["decision"] == "hike"
    assert "1/4 percentage point" in r["decision_size"]


def test_cut_statement_is_dovish():
    r = stance.score_text(FOMC_CUT)
    assert r["label"] == "Dovish" and r["score"] < -0.5
    assert r["decision"] == "cut"


def test_negated_cut_counts_as_hawkish_pushback():
    r = stance.score_text(HAWKISH_HOLD)
    assert r["decision"] == "hold"
    assert r["dovish_weight"] == 0          # "not ... appropriate to reduce" isn't a cut
    assert r["label"] == "Hawkish"


def test_reducing_inflation_is_not_a_rate_cut():
    r = stance.score_sentence("To reduce inflation, interest rates must stay high for longer.")
    assert ("dovish", "rate cut") not in r["cues"]
    assert r["hawkish"] > 0


@pytest.mark.parametrize("headline, decision, label", [
    ("Fed raises rates by 25 basis points as inflation stays sticky", "hike", "Hawkish"),
    ("RBI cuts repo rate by 50 bps to support growth amid weak demand", "cut", "Dovish"),
    ("Bank of England holds rates steady, signals cuts ahead", "hold", "Dovish"),
    ("BOJ governor opens the door to further rate hikes", None, "Hawkish"),
])
def test_headlines(headline, decision, label):
    r = stance.score_text(headline)
    assert r["decision"] == decision
    assert r["label"] == label


def test_text_without_policy_language_has_no_signal():
    r = stance.score_text("MAS and Deutsche Bundesbank advance cross-border digital asset settlement connectivity")
    assert r["label"] == "No clear signal" and r["score"] == 0


def test_sentence_splitter_keeps_abbreviations_together():
    parts = stance.split_sentences("The U.S. economy grew. Inflation fell to 2.1 percent in Sept. last year.")
    assert parts == ["The US economy grew.", "Inflation fell to 2.1 percent in Sept last year."]


def test_top_sentences_are_sorted_by_side():
    r = stance.score_text(FOMC_HIKE + " " + FOMC_CUT)
    assert r["top_hawkish"] and r["top_dovish"]
    assert all(s["hawkish"] > s["dovish"] for s in r["top_hawkish"])
    assert all(s["dovish"] > s["hawkish"] for s in r["top_dovish"])
