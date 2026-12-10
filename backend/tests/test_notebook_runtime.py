"""CPU checks for environment reuse, transfer verification and archive boundaries."""

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock

from scripts.notebook_runtime import NotebookRuntime, unpack_keyframes


class NotebookRuntimeTests(unittest.TestCase):
    def test_parallel_transfer_failure_prints_stderr_and_keeps_full_log(self):
        from concurrent.futures import ThreadPoolExecutor
        from contextlib import redirect_stdout
        import io
        import subprocess
        import sys

        self.runtime.stage = "download-keyframes"
        with redirect_stdout(io.StringIO()) as output:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    NotebookRuntime.run,
                    self.runtime,
                    [
                        sys.executable,
                        "-c",
                        'import sys; print("directory not found fixture", file=sys.stderr); sys.exit(3)',
                    ],
                )
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    future.result()
        self.assertEqual(error.exception.returncode, 3)
        self.assertIn("directory not found fixture", output.getvalue())
        self.assertIn(
            "directory not found fixture",
            (self.runtime.logs / "download-keyframes.log").read_text(),
        )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runtime = NotebookRuntime(self.root, self.root)
        self.runtime.run = Mock()

    def test_reuses_only_complete_environment_and_changed_requirements_reinstall(self):
        executable = (
            self.root
            / ".venvs/model"
            / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        )
        executable.parent.mkdir(parents=True)
        executable.touch()
        req = self.root / "requirements.txt"
        req.write_text("example==1")
        groups = [["-r", req]]
        self.assertEqual(self.runtime.ensure_env("model", groups), executable)
        self.assertEqual(self.runtime.run.call_count, 2)
        self.runtime.run.reset_mock()
        self.runtime.ensure_env("model", groups)
        self.runtime.run.assert_not_called()
        req.write_text("example==2")
        self.runtime.run.side_effect = RuntimeError("install failed")
        with self.assertRaisesRegex(RuntimeError, "install failed"):
            self.runtime.ensure_env("model", groups)
        stamp = json.loads(
            (executable.parent.parent / "notebook-runtime.json").read_text()
        )
        import hashlib

        self.assertNotEqual(
            stamp["requirements"][str(req)],
            hashlib.sha256(req.read_bytes()).hexdigest(),
        )

    def test_explicit_roots_and_resolved_binary_are_preserved(self):
        self.assertEqual(
            self.runtime.root("v3c", "ocr", "new-ocr-root"), "new-ocr-root"
        )
        self.runtime.rclone, self.runtime.config, self.runtime.remote = (
            "/private/bin/rclone",
            "private.conf",
            "iamtro:",
        )
        output = self.root / "00001.zip"
        output.touch()
        self.runtime.upload("objects-root", output)
        commands = [call.args[0] for call in self.runtime.run.call_args_list]
        self.assertTrue(all(c[0] == "/private/bin/rclone" for c in commands))
        self.assertIn("copyto", commands[0])
        self.assertIn("check", commands[1])
        self.assertIn("--one-way", commands[1])
        self.assertEqual(
            commands[0][commands[0].index("--drive-root-folder-id") + 1], "objects-root"
        )

    def test_keyframe_unpack_rejects_nested_or_duplicate_names(self):
        for names in [["000000.jpg"], ["../000000.jpg"], ["00001/000000.jpg"]]:
            archive = self.root / "source.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                for name in names:
                    bundle.writestr(name, b"fixture")
            if len(names[0]) == 10:
                self.assertEqual(
                    unpack_keyframes(archive, self.root / "frames"), {"000000"}
                )
            else:
                with self.assertRaises(ValueError):
                    unpack_keyframes(archive, self.root / "frames")


class NotebookOutputTests(unittest.TestCase):
    def test_plain_logs_keep_every_line_without_clearing_output(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        from scripts.notebook_progress import NotebookOutput

        with tempfile.TemporaryDirectory() as temp:
            output = NotebookOutput(Path(temp) / "extraction.log", plain_logs=True)
            with patch("IPython.display.clear_output") as clear:
                with redirect_stdout(io.StringIO()) as stream:
                    for i in range(30):
                        output.show(f"frame {i}")
            clear.assert_not_called()
            self.assertEqual(
                stream.getvalue().splitlines(), [f"frame {i}" for i in range(30)]
            )

    def test_reuses_one_bar_and_bounds_logs_after_next_video(self):
        from collections import deque
        from contextlib import nullcontext
        from types import SimpleNamespace
        from unittest.mock import patch

        from scripts.notebook_progress import NotebookOutput
        from scripts.progress import PREFIX

        class Bar:
            def __init__(self, total, **kwargs):
                self.total, self.n = total, 0

            def reset(self, total):
                self.total, self.n = total, 0

            def set_description(self, *args, **kwargs):
                pass

            def update(self, amount):
                self.n += amount

        output = NotebookOutput.__new__(NotebookOutput)
        output.plain_logs = False
        output.bars, output.lines, output.panel = {}, deque(maxlen=16), nullcontext()
        factory = Mock(side_effect=Bar)
        with (
            patch.dict(
                "sys.modules", {"IPython.display": SimpleNamespace(clear_output=Mock())}
            ),
            patch("tqdm.notebook.tqdm", factory),
            patch("builtins.print"),
        ):
            for n, total in [(0, 10), (10, 10), (0, 4), (4, 4)]:
                output.show(
                    PREFIX
                    + json.dumps(
                        dict(
                            event="progress",
                            slot=1,
                            desc="Embedding",
                            n=n,
                            total=total,
                            reset=n == 0,
                        )
                    )
                )
            for i in range(30):
                output.show(str(i))
        self.assertEqual(factory.call_count, 1)
        self.assertEqual(output.bars[1].n, 4)
        self.assertEqual(len(output.lines), 16)
        self.assertEqual(output.lines[0], "14")
