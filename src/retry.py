import functools
import logging
import time


def retry(max_attempts=3, delay=1, backoff=2, exceptions=(ConnectionError, TimeoutError)):
    if max_attempts < 1:
        raise ValueError('max_attempts must be positive')
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            current_delay = delay
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions:
                    if attempt == max_attempts:
                        raise
                    logging.warning('Transient error in %s, attempt %s/%s', func.__name__, attempt, max_attempts)
                    time.sleep(current_delay)
                    current_delay *= backoff
        return wrapper
    return decorator
