"""One shared HTTP session with retries, the right User-Agent per site, and timeouts.

Sites disagree about User-Agents: the Bank of England, CNBC and Yahoo refuse
requests that don't look like a browser, while FRED stalls requests that claim
to be a browser without the rest of a browser's headers. So the default is a
browser string and PLAIN_UA_HOSTS get a plain one.
"""
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/131.0 Safari/537.36")
PLAIN_UA = f"python-requests/{requests.__version__}"
PLAIN_UA_HOSTS = {"fred.stlouisfed.org"}
TIMEOUT = (10, 30)   # (connect, read) seconds; read is per chunk, not a total deadline

_local = threading.local()


def session():
    """A requests.Session per thread (Session objects aren't guaranteed thread-safe)."""
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        retry = Retry(total=2, connect=2, read=2, backoff_factor=0.8,
                      status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",))
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _local.session = s
    return s


def user_agent(url):
    return PLAIN_UA if urlparse(url).hostname in PLAIN_UA_HOSTS else BROWSER_UA


def get(url, params=None, timeout=TIMEOUT):
    """GET a URL and raise for HTTP errors."""
    response = session().get(url, params=params, timeout=timeout, headers={"User-Agent": user_agent(url)})
    response.raise_for_status()
    return response


def fetch_all(fn, keys, max_workers=8):
    """Run fn(key) for every key in parallel. Returns ({key: result}, {key: error message})."""
    keys = list(dict.fromkeys(keys))
    results, errors = {}, {}
    if not keys:
        return results, errors
    with ThreadPoolExecutor(max_workers=min(max_workers, len(keys))) as pool:
        futures = {key: pool.submit(fn, key) for key in keys}
        for key, future in futures.items():
            try:
                results[key] = future.result()
            except Exception as err:  # one failed source shouldn't take down the page
                errors[key] = f"{type(err).__name__}: {err}"
    return results, errors
