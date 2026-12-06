"""Hawkish / dovish scoring of central bank language, by transparent rules.

FinBERT tells you whether financial news sounds good or bad. That's a different
question from monetary *stance*: "inflation remains elevated" is negative news
but hawkish policy. This module scores stance with weighted phrase patterns:

  - each sentence is matched against hawkish cues (rate increases, inflation
    too high, further tightening, ...) and dovish cues (rate cuts, inflation
    easing, downside risks, weak growth, ...);
  - a cue preceded by a negation ("not appropriate to cut") doesn't count, and
    explicit push-back on cuts counts as hawkish;
  - the text's score is (hawkish - dovish) / (hawkish + dovish), from -1 (dovish)
    to +1 (hawkish).

It's quick and explainable (every point traces back to a phrase), but it's a
heuristic: read the sentences it highlights.
"""
import re

RATE_NOUN = (r"(?:federal funds rate|fed funds rate|target range|policy rates?|bank rate|cash rate|"
             r"(?:key |benchmark |official )?interest rates?|key (?:ecb )?(?:interest )?rates|deposit facility rate|"
             r"deposit rate|repo rate|reverse repo(?:rchase)? rate|official cash rate|ocr|loan prime rates?|lpr|"
             r"base rate|bi-?rate|overnight (?:policy |call )?rate|opr|selic(?: rate)?|borrowing costs)")
UP = r"(?:rais(?:e|ed|es|ing)|increas(?:e|ed|es|ing)|hik(?:e|ed|es|ing)|lift(?:s|ed|ing)?)"
DOWN = r"(?:lower(?:s|ed|ing)?|cut(?:s|ting)?|reduc(?:e|ed|es|ing)|decreas(?:e|ed|es|ing)|trim(?:s|med|ming)?)"
# Up to 60 characters within a sentence, but not across "inflation"/"prices", so that
# "to reduce inflation, interest rates must stay high" isn't read as a rate cut.
GAP = r"(?:(?!inflation|prices)[^.;]){0,60}?"
NEGATION = re.compile(r"\b(?:not|no|never|nor|unlikely|without|premature|n't|cannot|rather than)\b", re.I)


# Forward guidance in news and speeches: "signals cuts ahead", "opens the door to hikes".
GUIDANCE = (r"\b(?:signal(?:s|ed|ing)?|flag(?:s|ged|ging)?|hint(?:s|ed|ing)?|open(?:s|ed|ing)? (?:the )?door to|"
            r"pav(?:es|ed|ing) the way for|eye(?:s|ing)?|see(?:s|ing)? (?:room|scope) for)\b[^.;]{0,30}?\b")


def _action(verb):
    """A verb acting on a policy rate: 'raise the target range', 'cuts rates', ..."""
    return r"\b" + verb + r"\b" + GAP + r"\b" + RATE_NOUN + r"\b|\b" + verb + r"\s+(?:interest\s+)?rates\b"


_RAW_CUES = {
    "hawkish": [
        (_action(UP), 2.0, "rate increase"),
        (r"\b(?:further|additional|more)\s+(?:policy\s+)?(?:tightening|firming|rate increases|rate hikes|hikes)\b", 2.0, "further tightening"),
        (r"\b(?:tighten(?:s|ed|ing)?|firming)\b", 1.25, "tightening"),
        (r"\brestrictive\b", 1.0, "restrictive policy"),
        (r"\binflation(?:ary)?\b[^.;]{0,60}?\b(?:elevated|too high|high|higher|persistent(?:ly)?|sticky|stubborn|"
         r"ris(?:ing|en)|accelerat\w*|above (?:the |our )?(?:\S+ )?(?:target|goal|objective))\b", 1.5, "inflation too high"),
        (r"\bupside risks?\b[^.;]{0,50}?\b(?:inflation|prices)\b|\b(?:inflation|prices)\b[^.;]{0,50}?\bupside risks?\b",
         1.5, "upside inflation risk"),
        (r"\b(?:inflationary pressures?|price pressures?|wage pressures?|second[- ]round effects?|overheating|"
         r"de-?anchor\w*)\b", 1.0, "inflation pressure"),
        (r"\b(?:robust|strong|solid|tight|resilient)\b[^.;]{0,25}?\b(?:labou?r market|employment|job gains|"
         r"demand|growth|economy)\b", 0.75, "strong economy"),
        (r"\b(?:reduc\w+|shrink\w*|run-?off)\b[^.;]{0,40}?\b(?:balance sheet|securities holdings|asset holdings|"
         r"bond holdings)\b|\bquantitative tightening\b", 1.0, "balance-sheet reduction"),
        (r"\b(?:vigilant|resolute|prepared to (?:adjust|act|raise|tighten)|determined to (?:bring|return))\b", 0.75, "vigilance"),
        (r"\b(?:higher|high) for longer\b", 1.5, "higher for longer"),
        (GUIDANCE + r"(?:rate |interest rate )?(?:hikes?|increases?|tightening)\b", 1.5, "guidance toward hikes"),
    ],
    "dovish": [
        (_action(DOWN), 2.0, "rate cut"),
        (r"\b(?:further|additional|more)\s+(?:policy\s+)?(?:easing|accommodation|rate cuts|cuts|rate reductions)\b", 2.0, "further easing"),
        (r"\b(?:accommodat\w+|loosen\w*|stimul\w+|monetary easing|policy easing)\b", 1.25, "accommodation"),
        (r"\binflation(?:ary)?\b[^.;]{0,60}?\b(?:eas(?:ed|ing|es)|moderat\w+|declin\w+|slow(?:ed|ing|s)|subdued|"
         r"low|lower|fell|fallen|falling|cool\w*|return(?:ed|ing)? to|close to (?:the |our )?(?:target|goal)|"
         r"below (?:the |our )?(?:target|goal))\b", 1.25, "inflation easing"),
        (r"\bdisinflation\w*\b", 1.0, "disinflation"),
        (r"\bdownside risks?\b", 1.0, "downside risk"),
        (r"\b(?:weak\w*|soft\w*|slow\w*|deteriorat\w+|contract\w*|sluggish|subdued|cooling)\b[^.;]{0,30}?\b"
         r"(?:growth|economy|economic activity|activity|demand|labou?r market|employment|hiring|consumption|investment)\b",
         1.0, "weak economy"),
        (r"\b(?:unemployment|jobless)\b[^.;]{0,40}?\b(?:ris(?:ing|en|es)|increas\w+|higher|moved up|edged up)\b",
         1.0, "rising unemployment"),
        (r"\b(?:asset purchases?|quantitative easing|liquidity support|liquidity injections?)\b", 1.0, "asset purchases / liquidity"),
        (r"\bsupport (?:the )?(?:economy|economic growth|growth|employment|recovery|demand)\b", 1.0, "support growth"),
        (GUIDANCE + r"(?:rate |interest rate )?(?:cuts?|reductions?|easing)\b", 1.5, "guidance toward cuts"),
    ],
}
# Explicit push-back on easing ("does not expect it will be appropriate to reduce the target
# range", "premature to cut"): hawkish even though it contains dovish words.
PUSHBACK = re.compile(r"\b(?:not|no)\b[^.;]{0,40}?\b(?:appropriate|time|ready|rush|hurry|need)\s+to\s+"
                      r"(?:cut|lower|reduce|ease)\b|\bpremature to (?:cut|ease|lower|reduce)\b", re.I)
PUSHBACK_WEIGHT = 2.0

CUES = {side: [(re.compile(p, re.I), w, name) for p, w, name in cues] for side, cues in _RAW_CUES.items()}

DECISIONS = {
    "hike": re.compile(r"\b(?:decided|voted|agreed|chose)\s+to\s+(?:raise|increase|lift|hike)\b|\b" + UP + r"\b" + GAP +
                       r"\b" + RATE_NOUN + r"\b[^.;]{0,40}?\b(?:by|to)\b|\b" + UP + r"\s+(?:interest\s+)?rates\b", re.I),
    "cut": re.compile(r"\b(?:decided|voted|agreed|chose)\s+to\s+(?:lower|reduce|cut|trim)\b|\b" + DOWN + r"\b" + GAP +
                      r"\b" + RATE_NOUN + r"\b[^.;]{0,40}?\b(?:by|to)\b|\b" + DOWN + r"\s+(?:interest\s+)?rates\b", re.I),
    "hold": re.compile(r"\b(?:decided|voted|agreed|chose)\s+to\s+(?:maintain|keep|leave|hold)\b|\b(?:maintain(?:s|ed)?|"
                       r"keep(?:s)?|kept|leave(?:s)?|left|hold(?:s)?|held)\b[^.;]{0,60}?\b(?:" + RATE_NOUN +
                       r"|rates)\b|\b" + RATE_NOUN + r"\b[^.;]{0,60}?\bunchanged\b|\bon hold\b", re.I),
}
AMOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:basis points?|bps?|bp)\b|(\d+/\d+|\d*\.\d+)\s*(?:of a\s+)?percentage points?", re.I)

ABBREVIATIONS = {"U.S.": "US", "U.K.": "UK", "e.g.": "eg", "i.e.": "ie", "Mr.": "Mr", "Ms.": "Ms",
                 "Dr.": "Dr", "No.": "No", "vs.": "vs", "approx.": "approx", "Jan.": "Jan", "Feb.": "Feb",
                 "Aug.": "Aug", "Sept.": "Sept", "Sep.": "Sep", "Oct.": "Oct", "Nov.": "Nov", "Dec.": "Dec"}
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[\"'(\[]?[A-Z0-9])")


def split_sentences(text):
    """Rough sentence splitter that copes with common abbreviations like 'U.S.'."""
    text = re.sub(r"\s+", " ", text or "").strip()
    for abbr, plain in ABBREVIATIONS.items():
        text = text.replace(abbr, plain)
    return [s.strip() for s in SENTENCE_END.split(text) if len(s.strip()) > 2]


def _negated(sentence, start):
    """True if a negation word sits within the 40 characters before a match."""
    return bool(NEGATION.search(sentence[max(0, start - 40):start]))


def score_sentence(sentence):
    """Hawkish and dovish weights for one sentence, with the cues that fired."""
    result = {"sentence": sentence, "hawkish": 0.0, "dovish": 0.0, "cues": []}
    if PUSHBACK.search(sentence):
        result["hawkish"] += PUSHBACK_WEIGHT
        result["cues"].append(("hawkish", "push-back on easing"))
    for side, patterns in CUES.items():
        for pattern, weight, name in patterns:
            match = pattern.search(sentence)
            if match and not _negated(sentence, match.start()):
                result[side] += weight
                result["cues"].append((side, name))
    return result


def detect_decision(text):
    """'hike', 'cut' or 'hold' from the first policy action the text announces, else None.

    Looks at the opening sentences, where statements and headlines put the decision.
    """
    opening = " ".join(split_sentences(text)[:4])
    found = []
    for name, pattern in DECISIONS.items():
        match = pattern.search(opening)
        if match and not (name != "hold" and _negated(opening, match.start())):
            found.append((match.start(), name))
    if not found:
        return None, None
    start, name = min(found)
    amount = AMOUNT.search(opening[start:start + 220])
    return name, (amount.group(0) if amount and name != "hold" else None)


def label_for(score, total_weight):
    if total_weight < 1.0:
        return "No clear signal"
    if score >= 0.25:
        return "Hawkish"
    if score <= -0.25:
        return "Dovish"
    return "Balanced"


def score_text(text, top=3):
    """Score a statement, speech, minutes or headline. Positive = hawkish, negative = dovish."""
    sentences = [score_sentence(s) for s in split_sentences(text)]
    hawkish = sum(s["hawkish"] for s in sentences)
    dovish = sum(s["dovish"] for s in sentences)
    total = hawkish + dovish
    score = (hawkish - dovish) / total if total else 0.0
    decision, amount = detect_decision(text)
    by_net = sorted(sentences, key=lambda s: s["hawkish"] - s["dovish"])
    return {
        "score": round(score, 3),
        "label": label_for(score, total),
        "hawkish_weight": round(hawkish, 2),
        "dovish_weight": round(dovish, 2),
        "decision": decision,
        "decision_size": amount,
        "n_sentences": len(sentences),
        "top_hawkish": [s for s in reversed(by_net) if s["hawkish"] > s["dovish"]][:top],
        "top_dovish": [s for s in by_net if s["dovish"] > s["hawkish"]][:top],
        "sentences": sentences,
    }
