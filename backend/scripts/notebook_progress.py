"""Fixed tqdm.notebook widgets and one bounded log panel per notebook stage."""

import codecs
from collections import deque
import json
import re
import subprocess


def run_logged(command, cwd, env, log_path):
    from tqdm.notebook import tqdm
    from IPython.display import display, clear_output
    import ipywidgets as widgets
    from scripts.progress import PREFIX

    log_path.parent.mkdir(parents=True, exist_ok=True)
    panel = widgets.Output(layout={"height": "260px", "overflow": "auto"})
    display(panel)
    bars = {}
    lines = deque(maxlen=16)
    ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

    def show(line):
        line = ansi.sub("", line).strip()
        if not line:
            return
        if line.startswith(PREFIX):
            item = json.loads(line[len(PREFIX) :])
            if item["event"] == "progress":
                slot = item["slot"]
                if slot not in bars:
                    bars[slot] = tqdm(
                        total=item["total"], desc=item["desc"], leave=True
                    )
                bar = bars[slot]
                if item["reset"]:
                    bar.reset(total=item["total"])
                bar.set_description(item["desc"], refresh=False)
                bar.update(max(0, item["n"] - bar.n))
                return
            line = item.get("message", line)
        lines.append(line)
        with panel:
            clear_output(wait=True)
            print("\n".join(lines))

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    with log_path.open("a", encoding="utf-8") as log:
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
                    show(line)
            show(pending + decoder.decode(b"", final=True))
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
