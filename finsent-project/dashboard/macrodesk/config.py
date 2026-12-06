"""Watchlists and data sources. Edit this file to change what the dashboard tracks.

All sources are free and need no API key:
  - prices: Yahoo Finance (via yfinance)
  - policy rates: BIS central bank policy rates (daily, ~30 economies)
  - US macro: FRED (St. Louis Fed)
  - global annual macro: World Bank
  - communications and headlines: official RSS feeds and Google News RSS
"""
from dataclasses import dataclass


# --------------------------------------------------------------------------- markets

@dataclass(frozen=True)
class Asset:
    symbol: str          # Yahoo Finance ticker
    name: str
    group: str           # one of ASSET_GROUPS
    region: str = "Global"
    unit: str = "price"  # "price" (changes in %) or "yield" (level in %, changes in bp)


ASSET_GROUPS = ["Equities", "Rates", "FX", "Commodities", "Volatility", "Crypto"]

MARKETS = [
    # Equities
    Asset("^GSPC", "S&P 500", "Equities", "US"),
    Asset("^NDX", "Nasdaq 100", "Equities", "US"),
    Asset("^RUT", "Russell 2000", "Equities", "US"),
    Asset("^STOXX50E", "Euro Stoxx 50", "Equities", "Europe"),
    Asset("^FTSE", "FTSE 100", "Equities", "UK"),
    Asset("^N225", "Nikkei 225", "Equities", "Japan"),
    Asset("^HSI", "Hang Seng", "Equities", "Hong Kong"),
    Asset("000001.SS", "Shanghai Composite", "Equities", "China"),
    Asset("^STI", "Straits Times Index", "Equities", "Singapore"),
    Asset("^NSEI", "Nifty 50", "Equities", "India"),
    Asset("^KS11", "KOSPI", "Equities", "Korea"),
    Asset("^JKSE", "Jakarta Composite", "Equities", "Indonesia"),
    Asset("EEM", "MSCI EM (EEM ETF)", "Equities", "EM"),
    # US Treasury yields (Yahoo quotes these in percent)
    Asset("^IRX", "US 13-week T-bill", "Rates", "US", unit="yield"),
    Asset("^FVX", "US 5Y Treasury", "Rates", "US", unit="yield"),
    Asset("^TNX", "US 10Y Treasury", "Rates", "US", unit="yield"),
    Asset("^TYX", "US 30Y Treasury", "Rates", "US", unit="yield"),
    # FX (as quoted: EURUSD up = euro stronger; USD/JPY up = dollar stronger)
    Asset("DX-Y.NYB", "US Dollar Index (DXY)", "FX", "US"),
    Asset("EURUSD=X", "EUR/USD", "FX", "Europe"),
    Asset("JPY=X", "USD/JPY", "FX", "Japan"),
    Asset("GBPUSD=X", "GBP/USD", "FX", "UK"),
    Asset("CNY=X", "USD/CNY", "FX", "China"),
    Asset("SGD=X", "USD/SGD", "FX", "Singapore"),
    Asset("AUDUSD=X", "AUD/USD", "FX", "Australia"),
    Asset("INR=X", "USD/INR", "FX", "India"),
    Asset("KRW=X", "USD/KRW", "FX", "Korea"),
    Asset("IDR=X", "USD/IDR", "FX", "Indonesia"),
    # Commodities (front-month futures)
    Asset("CL=F", "WTI crude", "Commodities"),
    Asset("BZ=F", "Brent crude", "Commodities"),
    Asset("NG=F", "Natural gas (Henry Hub)", "Commodities"),
    Asset("GC=F", "Gold", "Commodities"),
    Asset("SI=F", "Silver", "Commodities"),
    Asset("HG=F", "Copper", "Commodities"),
    Asset("ZW=F", "Wheat", "Commodities"),
    Asset("ZC=F", "Corn", "Commodities"),
    # Volatility and risk appetite
    Asset("^VIX", "VIX (S&P 500 implied vol)", "Volatility", "US"),
    Asset("^MOVE", "MOVE (Treasury implied vol)", "Volatility", "US"),
    # Crypto
    Asset("BTC-USD", "Bitcoin", "Crypto"),
    Asset("ETH-USD", "Ether", "Crypto"),
]

ASSETS_BY_SYMBOL = {a.symbol: a for a in MARKETS}

# The tiles at the top of the Markets page.
HEADLINE_SYMBOLS = ["^GSPC", "^STI", "^TNX", "DX-Y.NYB", "SGD=X", "GC=F", "BZ=F", "^VIX"]


# --------------------------------------------------------------------------- central banks

@dataclass(frozen=True)
class CentralBank:
    code: str                 # short id used in the UI and by the analyst's tools
    name: str
    economy: str
    group: str                # "G10", "Asia", "EM", "Pegged"
    bis_area: str | None      # BIS WS_CBPOL REF_AREA code, or None if the bank has no policy rate
    instrument: str           # what the bank steers
    target: str = ""          # inflation objective (as published by the bank; check its site for changes)
    feeds: tuple[str, ...] = ()   # official RSS feeds that work without a key
    news_query: str = ""      # Google News query for its decisions and communications
    news_region: str = "US"   # Google News edition used for that query


CENTRAL_BANKS = [
    CentralBank("FED", "Federal Reserve", "United States", "G10", "US",
                "Fed funds target range (BIS series: mid-point)", "2% PCE inflation",
                feeds=("https://www.federalreserve.gov/feeds/press_monetary.xml",
                       "https://www.federalreserve.gov/feeds/speeches.xml"),
                news_query='"Federal Reserve" OR FOMC interest rates'),
    CentralBank("ECB", "European Central Bank", "Euro area", "G10", "XM",
                "Deposit facility rate (main refinancing rate before 18 Sep 2024)", "2% HICP inflation, symmetric",
                feeds=("https://www.ecb.europa.eu/rss/press.html",),
                news_query='"European Central Bank" OR ECB rates Lagarde'),
    CentralBank("BOE", "Bank of England", "United Kingdom", "G10", "GB",
                "Bank Rate", "2% CPI inflation",
                feeds=("https://www.bankofengland.co.uk/rss/news",),
                news_query='"Bank of England" interest rate MPC'),
    CentralBank("BOJ", "Bank of Japan", "Japan", "G10", "JP",
                "Uncollateralised overnight call rate (guidance level)", "2% CPI inflation",
                feeds=("https://www.boj.or.jp/en/rss/whatsnew.xml",),
                news_query='"Bank of Japan" OR BOJ rate Ueda'),
    CentralBank("PBOC", "People's Bank of China", "China", "Asia", "CN",
                "1-year Loan Prime Rate (also 7-day reverse repo, RRR, CNY fixing)", "CPI target set by the State Council",
                news_query='"People\'s Bank of China" OR PBOC rate cut OR loan prime rate'),
    CentralBank("MAS", "Monetary Authority of Singapore", "Singapore", "Asia", None,
                "S$NEER policy band (slope, width, mid-point); no policy interest rate",
                "Core inflation just under 2% over the medium term",
                news_query='"Monetary Authority of Singapore" monetary policy OR S$NEER',
                news_region="SG"),
    CentralBank("RBA", "Reserve Bank of Australia", "Australia", "G10", "AU",
                "Cash rate target", "2–3% CPI inflation",
                news_query='"Reserve Bank of Australia" cash rate'),
    CentralBank("BOC", "Bank of Canada", "Canada", "G10", "CA",
                "Overnight rate target", "2% CPI inflation (1–3% range)",
                news_query='"Bank of Canada" interest rate'),
    CentralBank("SNB", "Swiss National Bank", "Switzerland", "G10", "CH",
                "SNB policy rate", "0–2% CPI inflation",
                feeds=("https://www.snb.ch/public/en/rss/news",),
                news_query='"Swiss National Bank" rate'),
    CentralBank("RBNZ", "Reserve Bank of New Zealand", "New Zealand", "G10", "NZ",
                "Official cash rate", "1–3% CPI inflation",
                news_query='"Reserve Bank of New Zealand" OCR'),
    CentralBank("RIKSBANK", "Sveriges Riksbank", "Sweden", "G10", "SE",
                "Policy (repo) rate", "2% CPIF inflation",
                news_query="Riksbank policy rate"),
    CentralBank("NORGES", "Norges Bank", "Norway", "G10", "NO",
                "Policy (deposit) rate", "2% CPI inflation",
                news_query='"Norges Bank" policy rate'),
    CentralBank("RBI", "Reserve Bank of India", "India", "Asia", "IN",
                "Policy repo rate", "4% CPI inflation (±2pp band)",
                feeds=("https://www.rbi.org.in/pressreleases_rss.xml",),
                news_query='"Reserve Bank of India" repo rate', news_region="IN"),
    CentralBank("BOK", "Bank of Korea", "South Korea", "Asia", "KR",
                "Base rate", "2% CPI inflation",
                news_query='"Bank of Korea" base rate'),
    CentralBank("BI", "Bank Indonesia", "Indonesia", "Asia", "ID",
                "BI-Rate (7-day reverse repo)", "2.5% ±1pp CPI inflation",
                news_query='"Bank Indonesia" BI-Rate'),
    CentralBank("BNM", "Bank Negara Malaysia", "Malaysia", "Asia", "MY",
                "Overnight policy rate (OPR)", "No formal target",
                news_query='"Bank Negara Malaysia" OPR'),
    CentralBank("BOT", "Bank of Thailand", "Thailand", "Asia", "TH",
                "Policy rate", "1–3% headline inflation",
                news_query='"Bank of Thailand" policy rate'),
    CentralBank("BSP", "Bangko Sentral ng Pilipinas", "Philippines", "Asia", "PH",
                "Target reverse repurchase rate", "2–4% CPI inflation",
                news_query='"Bangko Sentral ng Pilipinas" policy rate'),
    CentralBank("HKMA", "Hong Kong Monetary Authority", "Hong Kong", "Pegged", "HK",
                "Base rate (USD peg: moves with the Fed)", "USD peg (7.75–7.85)",
                news_query="HKMA base rate"),
    CentralBank("SAMA", "Saudi Central Bank", "Saudi Arabia", "Pegged", "SA",
                "Repo rate (USD peg: moves with the Fed)", "USD peg",
                news_query="Saudi Central Bank repo rate"),
    CentralBank("DN", "Danmarks Nationalbank", "Denmark", "Pegged", "DK",
                "Current-account/CD rate (EUR peg: moves with the ECB)", "EUR peg (ERM II)",
                news_query="Danmarks Nationalbank rate"),
    CentralBank("BCB", "Banco Central do Brasil", "Brazil", "EM", "BR",
                "Selic target", "3% CPI inflation (±1.5pp)",
                news_query="Banco Central do Brasil Selic"),
    CentralBank("BANXICO", "Banco de México", "Mexico", "EM", "MX",
                "Overnight interbank rate target", "3% CPI inflation (±1pp)",
                news_query="Banxico interest rate"),
    CentralBank("SARB", "South African Reserve Bank", "South Africa", "EM", "ZA",
                "Repo rate", "",
                news_query='"South African Reserve Bank" repo rate'),
    CentralBank("CBRT", "Central Bank of the Republic of Türkiye", "Türkiye", "EM", "TR",
                "One-week repo rate", "5% CPI inflation (medium term)",
                news_query="Turkey central bank interest rate"),
]

BANKS_BY_CODE = {b.code: b for b in CENTRAL_BANKS}
BANK_BY_AREA = {b.bis_area: b for b in CENTRAL_BANKS if b.bis_area}

# Days on which a BIS series switches instrument, so the step isn't a policy decision.
BIS_SERIES_BREAKS = {"XM": ["2024-09-18"]}   # ECB: main refinancing rate -> deposit facility rate

# Banks shown first in the communications tracker.
TRACKED_COMMUNICATIONS = ["FED", "ECB", "BOE", "BOJ", "PBOC", "MAS", "RBA", "BOC", "SNB", "RBI", "BOK", "BI"]


# --------------------------------------------------------------------------- US macro (FRED)

@dataclass(frozen=True)
class MacroSeries:
    id: str          # FRED series id
    label: str
    category: str    # one of MACRO_CATEGORIES
    units: str
    transform: str = "level"  # how the dashboard shows it: level, yoy (% y/y), diff (change)


MACRO_CATEGORIES = ["Inflation", "Labour", "Growth", "Policy & rates", "Credit & conditions", "Liquidity"]

MACRO_SERIES = [
    MacroSeries("CPIAUCSL", "CPI inflation", "Inflation", "% y/y", "yoy"),
    MacroSeries("CPILFESL", "Core CPI inflation", "Inflation", "% y/y", "yoy"),
    MacroSeries("PCEPI", "PCE inflation", "Inflation", "% y/y", "yoy"),
    MacroSeries("PCEPILFE", "Core PCE inflation", "Inflation", "% y/y", "yoy"),
    MacroSeries("T5YIE", "5Y breakeven inflation", "Inflation", "%"),
    MacroSeries("T5YIFR", "5Y5Y forward inflation expectation", "Inflation", "%"),
    MacroSeries("UNRATE", "Unemployment rate", "Labour", "%"),
    MacroSeries("PAYEMS", "Nonfarm payrolls, monthly change", "Labour", "thousands", "diff"),
    MacroSeries("ICSA", "Initial jobless claims", "Labour", "claims"),
    MacroSeries("SAHMREALTIME", "Sahm rule recession indicator", "Labour", "pp"),
    MacroSeries("A191RL1Q225SBEA", "Real GDP growth (q/q annualised)", "Growth", "%"),
    MacroSeries("INDPRO", "Industrial production", "Growth", "% y/y", "yoy"),
    MacroSeries("RSAFS", "Retail sales", "Growth", "% y/y", "yoy"),
    MacroSeries("UMCSENT", "UMich consumer sentiment", "Growth", "index"),
    MacroSeries("DFEDTARU", "Fed funds target, upper bound", "Policy & rates", "%"),
    MacroSeries("EFFR", "Effective fed funds rate", "Policy & rates", "%"),
    MacroSeries("DGS2", "2Y Treasury yield", "Policy & rates", "%"),
    MacroSeries("DGS10", "10Y Treasury yield", "Policy & rates", "%"),
    MacroSeries("DFII10", "10Y real yield (TIPS)", "Policy & rates", "%"),
    MacroSeries("T10Y2Y", "10Y–2Y Treasury spread", "Policy & rates", "pp"),
    MacroSeries("T10Y3M", "10Y–3M Treasury spread", "Policy & rates", "pp"),
    MacroSeries("MORTGAGE30US", "30Y mortgage rate", "Policy & rates", "%"),
    MacroSeries("BAMLH0A0HYM2", "High-yield credit spread (OAS)", "Credit & conditions", "%"),
    MacroSeries("BAMLC0A0CM", "Investment-grade credit spread (OAS)", "Credit & conditions", "%"),
    MacroSeries("NFCI", "Chicago Fed financial conditions (NFCI)", "Credit & conditions", "index"),
    MacroSeries("STLFSI4", "St. Louis Fed financial stress", "Credit & conditions", "index"),
    MacroSeries("VIXCLS", "VIX (S&P 500 implied volatility)", "Credit & conditions", "index"),
    MacroSeries("DTWEXBGS", "Broad trade-weighted US dollar", "Credit & conditions", "index"),
    MacroSeries("WALCL", "Fed balance sheet (total assets)", "Liquidity", "$ mn"),
    MacroSeries("WRESBAL", "Bank reserves at the Fed", "Liquidity", "$ mn"),
    MacroSeries("RRPONTSYD", "Overnight reverse repo", "Liquidity", "$ bn"),
    MacroSeries("M2SL", "M2 money supply", "Liquidity", "% y/y", "yoy"),
]

MACRO_BY_ID = {m.id: m for m in MACRO_SERIES}

# Inputs to the Taylor-rule panel (not shown in the indicator table).
TAYLOR_INPUTS = {"core_pce": "PCEPILFE", "real_gdp": "GDPC1", "potential_gdp": "GDPPOT",
                 "upper": "DFEDTARU", "lower": "DFEDTARL"}


# --------------------------------------------------------------------------- global (World Bank)

WB_INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "GDP growth (%)",
    "FP.CPI.TOTL.ZG": "CPI inflation (%)",
    "SL.UEM.TOTL.ZS": "Unemployment (%)",
    "BN.CAB.XOKA.GD.ZS": "Current account (% of GDP)",
}

WB_COUNTRIES = {
    "WLD": "World", "USA": "United States", "EMU": "Euro area", "CHN": "China", "JPN": "Japan",
    "GBR": "United Kingdom", "IND": "India", "SGP": "Singapore", "IDN": "Indonesia",
    "MYS": "Malaysia", "THA": "Thailand", "PHL": "Philippines", "VNM": "Vietnam",
    "KOR": "Korea", "AUS": "Australia", "CAN": "Canada", "BRA": "Brazil", "MEX": "Mexico",
    "ZAF": "South Africa", "TUR": "Türkiye", "SAU": "Saudi Arabia",
}


# --------------------------------------------------------------------------- news topics

@dataclass(frozen=True)
class NewsTopic:
    key: str
    label: str
    query: str
    region: str = "US"


NEWS_TOPICS = [
    NewsTopic("global", "Global markets", "stock market OR bond yields OR global markets"),
    NewsTopic("fed", "Fed & US economy", '"Federal Reserve" OR inflation OR "US economy"'),
    NewsTopic("europe", "ECB & Europe", "ECB OR eurozone economy"),
    NewsTopic("china", "China economy", "China economy OR PBOC OR yuan"),
    NewsTopic("japan", "Japan & BoJ", '"Bank of Japan" OR yen OR "Japan economy"'),
    NewsTopic("singapore", "Singapore & ASEAN", "Singapore economy OR MAS OR ASEAN economy", "SG"),
    NewsTopic("energy", "Oil & energy", "oil prices OR OPEC OR natural gas prices"),
    NewsTopic("metals", "Gold & metals", "gold price OR copper price OR silver price"),
    NewsTopic("banks", "Banking sector", "banks earnings OR bank regulation OR Basel"),
    NewsTopic("trade", "Trade & geopolitics", "tariffs OR trade war OR sanctions economy"),
    NewsTopic("em", "Emerging markets", '"emerging markets" currencies OR bonds'),
]

TOPICS_BY_KEY = {t.key: t for t in NEWS_TOPICS}

# Market-news RSS feeds mixed into the "Global markets" topic.
MARKET_FEEDS = {
    "CNBC Economy": "https://www.cnbc.com/id/20910258/device/rss/rss.html",
    "Yahoo Finance (S&P 500)": "https://feeds.finance.yahoo.com/rss/2.0/headline?s=%5EGSPC&region=US&lang=en-US",
    "Investing.com": "https://www.investing.com/rss/news_25.rss",
}


# --------------------------------------------------------------------------- AI analyst web access

# Sites the analyst may search and read (max 64; each covers its subdomains). The Claude
# analyst's web_search/web_fetch and the Gemini analyst's read_web_page tool use this list.
WEB_DOMAINS = [
    # central banks and official sources
    "federalreserve.gov", "newyorkfed.org", "stlouisfed.org", "europa.eu", "bankofengland.co.uk",
    "boj.or.jp", "pbc.gov.cn", "mas.gov.sg", "rba.gov.au", "bankofcanada.ca", "snb.ch", "rbi.org.in",
    "bok.or.kr", "bi.go.id", "bnm.gov.my", "bot.or.th", "bsp.gov.ph", "hkma.gov.hk", "rbnz.govt.nz",
    "bis.org", "imf.org", "worldbank.org", "oecd.org", "wto.org",
    # statistics and fiscal agencies
    "treasury.gov", "bls.gov", "bea.gov", "census.gov", "cbo.gov", "ons.gov.uk", "singstat.gov.sg",
    "mti.gov.sg", "stats.gov.cn", "eia.gov", "iea.org", "opec.org", "ustr.gov", "whitehouse.gov",
    # news, market data and research
    "reuters.com", "bloomberg.com", "ft.com", "wsj.com", "cnbc.com", "economist.com", "apnews.com",
    "marketwatch.com", "barrons.com", "businesstimes.com.sg", "straitstimes.com", "channelnewsasia.com",
    "scmp.com", "nikkei.com", "theedgesingapore.com", "investing.com", "yahoo.com", "tradingeconomics.com",
    "cmegroup.com", "piie.com", "brookings.edu", "nber.org", "cfr.org",
]


# --------------------------------------------------------------------------- sentiment models

DEFAULT_SENTIMENT_MODEL = "ProsusAI/finbert"
SENTIMENT_MODELS = {
    "ProsusAI/finbert": "FinBERT (ProsusAI), fine-tuned on Financial PhraseBank",
    "yiyanghkust/finbert-tone": "FinBERT-tone (Yang et al.), fine-tuned on analyst reports",
}
# Where `python src/train.py ... --save_model models/finsent-finbert` puts this project's own model.
LOCAL_MODEL_SUBDIR = "models/finsent-finbert"
