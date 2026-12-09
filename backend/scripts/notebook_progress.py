"""Persistent tqdm.notebook bars and bounded logs, shared by every notebook worker."""

import codecs
import json
import re
import subprocess
from collections import deque
from pathlib import Path

_PANELS = {}
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_LEGACY_BAR = re.compile(r"^(.*?):\s*\d+%\|.*?\|\s*(\d+)/(\d+)")


class NotebookOutput:
    def __init__(self, log_path, *, plain_logs=False):
        self.path = Path(log_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.plain_logs = plain_logs
        self.bars, self.lines = {}, deque(maxlen=16)
        if not plain_logs:
            import ipywidgets as widgets
            from IPython.display import display

            self.panel = widgets.Output(layout={"height": "260px", "overflow": "auto"})
            display(self.panel)

    def show(self, line):
        from IPython.display import clear_output
        from scripts.progress import PREFIX
        from tqdm.notebook import tqdm

        line = _ANSI.sub("", line).strip()
        if not line:
            return
        item = None
        if line.startswith(PREFIX):
            try:
                item = json.loads(line[len(PREFIX) :])
            except ValueError:
                item = None
        else:
            match = _LEGACY_BAR.match(line)
            if match:
                desc, n, total = match.groups()
                item = dict(
                    event="progress", slot=desc, desc=desc, n=int(n), total=int(total)
                )
        if item and item.get("event") == "progress":
            slot = item["slot"]
            if slot not in self.bars:
                self.bars[slot] = tqdm(
                    total=item["total"], desc=item["desc"], leave=True
                )
            bar = self.bars[slot]
            if item.get("reset") or item["n"] < bar.n or item["total"] != bar.total:
                bar.reset(total=item["total"])
            bar.set_description(item["desc"], refresh=False)
            bar.update(max(0, item["n"] - bar.n))
            return
        message = item.get("message", line) if item else line
        if self.plain_logs:
            print(message, flush=True)
            return
        self.lines.append(message)
        with self.panel:
            clear_output(wait=True)
            print("\n".join(self.lines))

    def feed(self, line):
        """Persistent-worker callback: keep full logs while rendering bounded output."""
        with self.path.open("a", encoding="utf-8") as log:
            log.write(line)
        for part in line.replace("\r", "\n").splitlines():
            self.show(part)


def output_for(log_path, *, plain_logs=False):
    key = (str(Path(log_path).resolve()), plain_logs)
    if key not in _PANELS:
        _PANELS[key] = NotebookOutput(log_path, plain_logs=plain_logs)
    return _PANELS[key]


def run_logged(command, cwd, env, log_path, *, plain_logs=False):
    output = output_for(log_path, plain_logs=plain_logs)
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    with Path(log_path).open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(x) for x in command],
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        try:
            for chunk in iter(lambda: process.stdout.read(4096), b""):
                text = decoder.decode(chunk)
                log.write(text)
                log.flush()
                pending += text.replace("\r", "\n")
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    output.show(line)
            output.show(pending + decoder.decode(b"", final=True))
            if process.wait():
                raise RuntimeError(
                    f"Command failed ({process.returncode}); full log: {log_path}"
                )
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()
