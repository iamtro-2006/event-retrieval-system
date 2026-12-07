"""Request-local operational progress; the API chooses its transport."""

from contextvars import ContextVar

observer = ContextVar("retrieval_step_observer", default=None)


def emit_step(**event):
    callback = observer.get()
    if callback is not None:
        callback(event)
