"""Replacing a file in one step, so nobody ever reads half of it."""
import os, time


def swap(new, old):
    """Windows refuses while somebody reads the old one, a virus scanner for example. That
    takes moments, so it is worth trying again."""
    end = time.monotonic() + 3
    while True:
        try:
            return os.replace(new, old)
        except PermissionError:
            if os.name != "nt" or time.monotonic() > end:
                raise
            time.sleep(0.02)
