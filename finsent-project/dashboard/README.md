# The Macro Desk

A financial dashboard built on this project's FinBERT work, styled like a Wall Street broadsheet printed on dollar-bill paper. It covers live markets, a central bank and macro policy tracker, FinBERT news sentiment, and **Wallify**, an AI analyst that thinks like a macro strategist and central-bank watcher.

| Page | What it shows |
|---|---|
| **Markets** | About 40 assets across equities (US, Europe, Japan, China, Hong Kong, Singapore, India, Korea, Indonesia, EM), US Treasury yields, FX (including USD/SGD), commodities, volatility and crypto. Headline tiles with sparklines, a performance table over 1D–1Y, ranked movers, rebased comparisons and the Treasury curve over time. |
| **Central Banks** | *Policy board*: about 25 central banks with their rate, last move, 3- and 12-month changes and cycle phase (hiking, cutting, paused). *Rate paths*: policy-rate history and each bank's decision log. *Fed lens*: Taylor-rule and balanced-approach benchmarks against the actual fed funds rate, the real policy rate and the 2-year spread. *Communications*: official releases and news for each bank, scored hawkish/dovish, with any decision detected and FinBERT sentiment. *Stance lab*: score any statement sentence by sentence, or redline two statements (like FOMC statement comparisons). |
| **Economy** | Recession and stress signals (yield curve, Sahm rule, high-yield spreads, financial conditions, VIX), then US inflation, labour, growth, rates and curve, credit, and Fed liquidity from FRED, plus a World Bank snapshot of 20 economies. |
| **News Sentiment** | Headlines on 11 topics (Fed, ECB, China, Japan, Singapore and ASEAN, oil, metals, banks, trade, EM) or any query, scored with FinBERT: net sentiment, label mix, daily trend and the headlines. You can also score your own text. |
| **Ask Wallify** | Chat with Wallify, a macro strategist that works from the dashboard's own data (12 tools) and from trusted sources, on Gemini or Claude. |
| **Research** | The research behind it: learning curves, the paired FinBERT − BERT comparison, and how to plug your own fine-tuned model into the dashboard. |

Every page carries the masthead with the New York dateline and NYSE status, and a ticker tape of about 20 markets. All market data is free and needs no keys: Yahoo Finance (prices), the BIS (policy rates), FRED (US macro), the World Bank (global annual data), central bank RSS feeds and Google News. Only Wallify needs an API key.

## Run it

From the project folder (`finsent-project/`), with Python 3.10+:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

Start it from the project folder, so Streamlit finds the theme in `.streamlit/config.toml`. It opens at http://localhost:8501. To reach it from other devices on your network, add `--server.address 0.0.0.0` and open `http://<your-ip>:8501`. On Windows that also needs the network set to Private, with Python allowed through the firewall.

The first visit to News Sentiment downloads FinBERT (about 440 MB) and takes a minute or two on a CPU. After that, data is cached: prices for 10 minutes, feeds for 15, FRED for 6 hours and the BIS for 12. **Refresh data**, at the foot of every page, clears the caches.

`pip install torch` gives the CPU build on Windows, which is plenty for headlines. To use an NVIDIA GPU, install a CUDA build of PyTorch first (see pytorch.org).

## Settings: the `.env` file

Models and keys live in `finsent-project/.env` (start from `.env.example`). The dashboard reads the file at start-up, so restart it after editing.

| Setting | What it does |
|---|---|
| `CHAT_PROVIDER` | Which LLM runs Wallify: `gemini` (Google) or `anthropic` (Claude). |
| `CHAT_MODEL` | The model for that provider, e.g. `gemini-4-hydrogen` (the Gemini default), or `claude-opus-5-5` (the Claude default). |
| `CHAT_FALLBACK_MODEL` | Gemini only: a backup model, e.g. `gemini-3.5-flash-lite`. Wallify switches to it automatically when the main model is out of quota or overloaded. |
| `GEMINI_API_KEY` | Your key from Google AI Studio, for `gemini`. `GOOGLE_API_KEY` also works. |
| `ANTHROPIC_API_KEY` | Your key from platform.claude.com, for `anthropic`. |
| `SENTIMENT_MODEL` | The FinBERT model for news sentiment: any Hugging Face sentiment model, or `local:models/finsent-finbert` for your own (see below). |

`.env` holds secrets: keep it out of version control (it's in `.gitignore`) and out of the zip you upload to Colab.

## Wallify, the AI analyst

Wallify is prompted to work like a senior macro strategist. It quotes numbers from the dashboard's data, not from memory, and checks recent events before commenting. It traces transmission channels across rates, FX, equities, credit and commodities, gives scenarios with signposts, and connects global moves to local ones (for example, the Fed path through USD/SGD and MAS to Singapore banks and REITs). It doesn't give personal investment advice. Both providers share the system prompt (`macrodesk/agent_spec.py`) and the tools (`macrodesk/tools.py`). When the model calls a tool such as `get_policy_rates`, `compute_taylor_rule` or `get_news_sentiment`, the dashboard runs it on your machine and sends the result back.

**Gemini** (`CHAT_PROVIDER=gemini`) needs no setup beyond the key. The dashboard runs the conversation loop itself: it streams the answer, runs the tools Gemini asks for, and sends the results back. Gemini can also read pages on about 60 trusted sites (central banks, statistics agencies, the IMF, BIS and OECD, and the main financial news outlets) with a `read_web_page` tool. Conversations are saved in `dashboard/.chats/`, so you can resume them. If Gemini is overloaded or you hit a rate limit, the chat says so and retries with backoff. Free-tier keys allow only a few requests per minute and per day, and one answer can take several requests (one per round of tool calls).

**Claude** (`CHAT_PROVIDER=anthropic`) runs as a [Claude Managed Agent](https://platform.claude.com/docs): Anthropic runs the agent loop, with web search and web fetch on the same trusted sites. Open the Analyst Desk and click **Set up the analyst**, or run `python dashboard/setup_agent.py`. This creates a Managed Agents environment and agent on your account once, and saves their IDs to `dashboard/.agent.json`. Each conversation is billed for model tokens, web searches ($10 per 1,000) and session running time ($0.08 per hour). Each has a hard spending cap, $2 by default and adjustable in the sidebar. Conversations are stored on Anthropic's side until you delete them. Managed Agents is a beta API.

**Which Gemini model.** In December 2026 we tested the available models on Wallify's real tasks: the full tool-using loop, at Balanced depth, on a Taylor-rule question and a MAS/Singapore question.

| Model | Full answer | Notes |
|---|---|---|
| `gemini-4-hydrogen` | about 55 s | The best answers both times (accurate, with context and sensitivities), no busy errors. The default. |
| `gemini-3.5-flash-lite` | 17–40 s | The fastest, never busy; accurate but shallower. The default backup. |
| `gemini-3.8-flash` | 90–130 s | Very good, slower. |
| `gemini-3.7-flash` | 2.5–10 min | Often overloaded at the time. |

`gemini-3.6-flash` and `gemini-3.5-flash` were overloaded (503), and `gemini-4-neon` was out of free-tier quota (429). Demand changes over time, so the backup model covers busy spells.

**Depth.** *Balanced* (the default) is the best mix of speed and quality. *Thorough* means high effort on Claude and a high thinking level on Gemini; it's slower and was more often refused as busy. *Quick* is the fastest. Depth applies when a conversation starts.

**Status messages.** While it works, the chat says what Wallify is doing ("Wallify is checking central bank policy rates...", "Wallify is retrying in 4s..."). Errors you can fix, such as a rate limit, a bad key or an unknown model, name the provider.

## The look

The pages are a Wall Street broadsheet printed on dollar-bill paper:

- **Paper:** pale green currency paper (`#eaeddc`), with the fine "lathe work" lines and guilloche rosettes found on banknotes.
- **Masthead:** framed like the top of a bill, with a black seal and a green seal and the line "In Data We Trust".
- **Type:** Playfair Display headlines over Libre Franklin text (the classic New York newspaper sans), and IBM Plex Mono on the greenback-and-gold ticker tape.
- **Sidebar:** the deep green of a bill's back.
- **Dark mode:** the vault at night, with engraving-ink green and gold.

The textures are drawn as SVG in code (`macrodesk/textures.py`), with no image files. Tiles, charts and chat sit on solid "printed panels", so the texture never interferes with the data. The theme colours and fonts are in `.streamlit/config.toml`; the masthead, ticker tape, texture and page headers are in `macrodesk/chrome.py`. The fonts load from Google Fonts.

Chart colours are a "Wall Street" palette of navy, brass, teal, copper, violet, crimson, steel and olive, used in that fixed order. It was checked with a colour-accessibility validator against both page colours: neighbouring series stay distinguishable under colour-blindness simulation (ΔE 10.1 on paper, 11.9 in the vault), with lightness, saturation and contrast in range. Brass sits just under 3:1 on the light paper, which is why every chart has a "Show data" table. Ups and downs use navy and crimson, with arrows on the tape and in tiles.

## Use your own FinBERT model

The News Sentiment page uses `ProsusAI/finbert` by default. It's fine-tuned on Financial PhraseBank, so it's good for live news but not a fair benchmark: the study's leakage check shows it has already seen our test sentences. To score news with the model from this study, add `--save_model` to a training run, on Colab or locally:

```bash
python src/train.py --model finbert --lr 5e-5 --n_labels all --seed 0 --results_dir results_main --save_model models/finsent-finbert
```

If that run is already in `results_main/results.csv`, it is trained again to get the model, but its row isn't added twice. On Colab, download the folder with `!zip -r finsent-model.zip models/finsent-finbert` and `files.download('finsent-model.zip')`, then unzip it into the project folder. It then appears as **Your FinBERT** in the model picker. To make it the default, set `SENTIMENT_MODEL=local:models/finsent-finbert` in `.env`. The dashboard reproduces the study's head exactly: the mean of the token vectors, then the linear layer.

## How the stance score works

FinBERT answers "is this good or bad news?", which isn't the same as "is this hawkish or dovish?". *Fed signals more rate hikes as inflation stays sticky* reads as positive to FinBERT but is hawkish. So the tracker scores stance separately (`macrodesk/stance.py`), with transparent phrase rules:

- **Hawkish** cues include rate increases, inflation "elevated", "persistent" or "above target", upside inflation risks, "further tightening", "restrictive", "higher for longer", balance-sheet runoff and guidance toward hikes.
- **Dovish** cues include rate cuts, inflation easing or near target, downside risks, weakening growth, rising unemployment, accommodation, asset purchases and guidance toward cuts.
- A cue after a negation doesn't count. Explicit push-back on easing ("does not expect it will be appropriate to reduce the target range") counts as hawkish.
- The score is (hawkish − dovish) / (hawkish + dovish), from −1 to +1. The scorer also detects a hike, cut or hold, and its size, from the opening sentences.

Every point can be traced to a phrase (hover a sentence in the Stance lab), but it is a heuristic: read the sentences it highlights.

## Customise

- `macrodesk/config.py`: the market watchlist, the central banks (with their BIS codes, feeds, news queries and inflation objectives), the FRED series, the World Bank countries, the news topics and the analyst's trusted sites (at most 64).
- `macrodesk/agent_spec.py`: the analyst's system prompt and default depth.
- `macrodesk/tools.py`: the analyst's tools. Add a function with the `@tool` decorator and both providers get it (Claude after the next sync).
- `macrodesk/chrome.py` and `.streamlit/config.toml`: the look.

## Tests

```bash
cd dashboard
python -m pytest tests -q
```

The 99 tests run offline, with no keys and no network:

- the stance rules, macro calculations, the cache, policy-rate logic and feed parsing;
- the tool registry, the trusted-site page reader, and the agent definition's API limits;
- the `.env` settings;
- both analyst clients, driven by simulated streams: tool calls answered in parallel, Gemini's thought signatures kept across a restart and shown only to the model that made them, rate-limit retries and the switch to the backup model, refusals, a dropped stream reconnected without duplicates, and an interrupted turn recovered;
- headless page rendering with Streamlit's AppTest, and a model saved in `--save_model` format round-tripping.

## Files

| Path | Purpose |
|---|---|
| `app.py` | Entry point: section navigation, masthead, ticker tape and colophon |
| `views/` | One script per page |
| `macrodesk/markets.py`, `fred.py`, `policy_rates.py`, `worldbank.py`, `feeds.py` | Data sources |
| `macrodesk/sentiment.py`, `stance.py`, `insights.py`, `macro_calcs.py` | FinBERT, stance scoring, scored feeds, Taylor rule and risk signals |
| `macrodesk/agent_spec.py`, `tools.py` | The analyst's prompt and tools, shared by both providers |
| `macrodesk/gemini_analyst.py`, `analyst.py` | The Gemini client, and the Claude (Managed Agents) client |
| `macrodesk/settings.py` | Reads the `.env` settings |
| `macrodesk/chrome.py`, `textures.py`, `ui.py` | The look: masthead, ticker tape, banknote textures, chart styling and colours |
| `macrodesk/cache.py`, `http.py` | Caching, HTTP with retries |
| `setup_agent.py` | Creates or updates the Claude analyst from the command line |

## Troubleshooting

- **A page says a source couldn't be reached.** Free endpoints occasionally rate-limit or stall. The rest of the page still works; wait a minute and press **Refresh data**.
- **Policy rates look a few weeks old for some banks.** The BIS publishes with a lag that varies by country. The board shows each bank's *as of* date, and the analyst checks the news for newer decisions.
- **Wallify is slow or says the model is busy (429 or 503).** The model is overloaded or the key hit its limit. Wallify retries, then switches to `CHAT_FALLBACK_MODEL`. For heavy use, enable billing on the key, or set `CHAT_MODEL` to another Gemini model.
- **"The analyst or this conversation wasn't found" (Claude).** You probably switched API keys or workspaces. Delete `dashboard/.agent.json` and set the analyst up again.
- **The page looks plain, without the newspaper fonts.** Start Streamlit from the project folder (where `.streamlit/` is) and check that the browser can reach Google Fonts.

The data is for research and education, not investment advice. Prices may be delayed.

The dashboard code was drafted with help from Claude (Anthropic), like the rest of this project; see the note in the project README.
