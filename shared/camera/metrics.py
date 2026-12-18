"""Small Linux process and swap counters for camera comparisons."""
from pathlib import Path


def read_counters(path, keys):
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return {}
    counters = {}
    for line in lines:
        words = line.split()
        if len(words) >= 2 and (name := words[0].rstrip(':')) in keys:
            counters[name] = int(words[1])
    return counters
