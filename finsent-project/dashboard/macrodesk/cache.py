"""A small time-based cache shared by the pages, the analyst's tools and the tests.

Streamlit's own st.cache_data only exists inside a running app, but the same data
functions are also called by the AI analyst's tools and by the tests, so the
package caches with this instead. It's process-wide: every browser session of
the app reuses the same downloads.
"""
import functools
import threading
import time

_registry = []   # every cached function, so the app's Refresh button can clear them all


def clear_all():
    for fn in _registry:
        fn.cache_clear()


def ttl_cache(seconds, maxsize=256):
    """Remember a function's result for `seconds`, keyed by its (hashable) arguments.

    Only one call per key runs at a time, so ten sessions opening the same page
    trigger one download, not ten. Exceptions are not cached. Results that have a
    `.copy()` method (DataFrames, Series) are copied on the way out, so a caller
    that edits its result can't corrupt the cached one.
    """
    def decorator(fn):
        store = {}        # key -> (time stored, value)
        key_locks = {}    # key -> lock held while that key is being computed
        guard = threading.Lock()

        def fresh(key):
            hit = store.get(key)
            return hit if hit is not None and time.monotonic() - hit[0] < seconds else None

        def out(value):
            return value.copy() if hasattr(value, "copy") and not isinstance(value, (dict, list, set)) else value

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = (args, tuple(sorted(kwargs.items())))
            with guard:
                hit = fresh(key)
                if hit:
                    return out(hit[1])
                lock = key_locks.setdefault(key, threading.Lock())
            with lock:
                with guard:
                    hit = fresh(key)
                if hit:
                    return out(hit[1])
                value = fn(*args, **kwargs)
                with guard:
                    while len(store) >= maxsize:
                        oldest = min(store, key=lambda k: store[k][0])
                        store.pop(oldest)
                        key_locks.pop(oldest, None)
                    store[key] = (time.monotonic(), value)
                return out(value)

        def cache_clear():
            with guard:
                store.clear()
                key_locks.clear()

        wrapper.cache_clear = cache_clear
        _registry.append(wrapper)
        return wrapper
    return decorator
