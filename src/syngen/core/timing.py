import logging
import time

__all__ = ["time_func"]

log = logging.getLogger(__name__)

def time_func(func):
    """Decorator to time a function."""
    def _time(*args, **kwargs):
        t_start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        log.info(f"{func.__name__} took {end - t_start} seconds")
        return result
    return _time