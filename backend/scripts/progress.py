"""CLI progress with a newline event protocol for notebook widget rendering."""

import json
import logging
import os
import sys
import threading

from tqdm.auto import tqdm

NOTEBOOK_EVENTS = os.environ.get('ERS_NOTEBOOK_PROGRESS') == '1'
PREFIX = "ERS_EVENT "
_OUTPUT_LOCK = threading.Lock()


def event(kind, **values):
    with _OUTPUT_LOCK:
        print(
            PREFIX + json.dumps({"event": kind, **values}, ensure_ascii=False),
            flush=True,
        )


def progress(items, desc="", position=0, **kwargs):
    if not NOTEBOOK_EVENTS:
        yield from tqdm(items, desc=desc, position=position, **kwargs)
        return
    total = len(items)
    event("progress", slot=position, desc=desc, total=total, n=0, reset=True)
    for n, item in enumerate(items, 1):
        yield item
        event("progress", slot=position, desc=desc, total=total, n=n, reset=False)


def log_message(message):
    if NOTEBOOK_EVENTS:
        event("log", message=message)
    else:
        tqdm.write(message, file=sys.stderr)


class LogHandler(logging.Handler):
    def emit(self, record):
        log_message(self.format(record))


class EventBar:
    def __init__(
        self, items=None, total=None, desc="", position=0, initial=0, **kwargs
    ):
        self.items = items
        self.total = total if total is not None else len(items)
        self.desc, self.position, self.n = desc, position, initial
        event(
            "progress", slot=position, desc=desc, total=self.total, n=self.n, reset=True
        )

    def update(self, amount=1):
        self.n += amount
        event(
            "progress",
            slot=self.position,
            desc=self.desc,
            total=self.total,
            n=self.n,
            reset=False,
        )

    def __iter__(self):
        for item in self.items:
            yield item
            self.update()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def bar(*args, **kwargs):
    return EventBar(*args, **kwargs) if NOTEBOOK_EVENTS else tqdm(*args, **kwargs)
