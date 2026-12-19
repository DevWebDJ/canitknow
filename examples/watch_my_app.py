"""No examples to write: put @watch on your function, run your app, read the report.

Run:  python examples/watch_my_app.py

This script plays a small app: a search tool whose results go through a function
that keeps only the text. In your project you only add the `@watch` line and run
`canitknow report` afterwards. Here the recordings go to a temporary folder.
"""
import os
import random
import tempfile

os.environ["CANITKNOW_DIR"] = tempfile.mkdtemp(prefix="canitknow-example-")

from canitknow import find_hidden, load_recordings, watch  # noqa: E402


@watch
def to_agent_input(result):
    return {"text": result["text"]}          # the bug: the error flag is left behind


def search_customers(rng):
    """Stands in for a real tool. Sometimes it finds nothing, sometimes it crashes."""
    roll = rng.random()
    if roll < 0.1:
        return {"text": "not found", "is_error": True, "took_ms": rng.randint(40, 900)}
    if roll < 0.4:
        return {"text": "not found", "is_error": False, "took_ms": rng.randint(40, 900)}
    return {"text": f"{rng.randint(1, 9)} customers", "is_error": False, "took_ms": rng.randint(40, 900)}


rng = random.Random(1)
for _ in range(200):                         # your app, running as usual
    to_agent_input(search_customers(rng))

print(find_hidden(load_recordings()[0]))     # the same report as `canitknow report`
