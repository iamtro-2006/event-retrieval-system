"""End-to-end tests for the Antigravity CLI bridge (MCP + Fast/Deep search)."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from src.antigravity_bridge import antigravity_status, parse_agy_models, resolve_model_args


def _write_fake_agy(directory: Path, mode: str) -> Path:
    """Create a fake `agy` executable speaking real stream-json + MCP HTTP."""
    script = directory / "fake_agy.py"
    script.write_text(
        textwrap.dedent(
            f"""\
            #!{sys.executable}
            import json, os, sys, urllib.request
            from pathlib import Path

            MODE = {mode!r}

            if len(sys.argv) >= 2 and sys.argv[1] == "models":
                print("gemini-4-neon-xhigh    Gemini Neon (XHigh)")
                print("gemini-4-neon-high     Gemini Neon (High)")
                print("gemini-4-neon-medium   Gemini Neon (Medium)")
                print("gemini-4-neon-low      Gemini Neon (Low)")
                print("gemini-helium-high     Gemini Helium (High)")
                print("gemini-helium-low      Gemini Helium (Low)")
                sys.exit(0)

            cwd = Path.cwd()
            mcp_cfg_path = cwd / ".agents" / "mcp_config.json"
            mcp_url = None
            mcp_headers = {{}}
            if mcp_cfg_path.is_file():
                cfg = json.loads(mcp_cfg_path.read_text(encoding="utf-8"))
                srv = cfg["mcpServers"]["ers_search"]
                mcp_url = srv["serverUrl"]
                mcp_headers = srv.get("headers", {{}})

            def mcp_call(method, params=None, rpc_id=1):
                body = json.dumps({{"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {{}}}}).encode()
                req = urllib.request.Request(
                    mcp_url,
                    data=body,
                    headers={{"Content-Type": "application/json", **mcp_headers}},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
                with opener.open(req, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            print(json.dumps({{"event": "init", "conversation_id": "conv-1", "init": {{"cwd": str(cwd), "model": "gemini-4-neon-high"}}}}), flush=True)

            # Vision-only sub-turn (no MCP config, local contact sheets present)
            if mcp_url is None:
                line = sys.stdin.readline()
                sheets = sorted(cwd.glob("sheet_*.jpg"))
                assert sheets, "Expected contact sheet JPEG in isolated review dir"
                obs = f"Reviewed {{len(sheets)}} contact sheet(s): #1 matches the target red car scene clearly."
                print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "DONE", "text_delta": obs}}}}), flush=True)
                print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": obs}}}}), flush=True)
                sys.exit(0)

            # Initialize MCP & list tools
            mcp_call("initialize", {{"protocolVersion": "2025-03-26"}}, rpc_id=1)
            listed = mcp_call("tools/list", {{}}, rpc_id=2)["result"]["tools"]
            tool_names = [t["name"] for t in listed]

            first_line = sys.stdin.readline()
            user_msg = json.loads(first_line)

            if MODE == "fast":
                assert tool_names == ["search"], f"Fast should expose only search, got {{tool_names}}"
                res = mcp_call("tools/call", {{"name": "search", "arguments": {{"plans": [
                    {{"label": "Semantic Search · Red car", "mode": "semantic", "query": "red car on road", "top_k": 5}},
                    {{"label": "ASR → Visual · Car dialogue", "mode": "pipeline", "direction": "top_down", "top_k": 5, "steps": [
                        {{"id": "s1", "action": "retrieve", "source": "asr", "queries": ["red car"], "limit": 10}},
                        {{"id": "s2", "action": "map", "inputs": ["s1"]}},
                        {{"id": "s3", "action": "score", "inputs": ["s2"], "source": "visual", "queries": ["red car on road"]}},
                        {{"id": "s4", "action": "rank", "inputs": ["s3"], "score_field": "visual_score"}},
                        {{"id": "s5", "action": "select", "inputs": ["s4"], "limit": 5}},
                    ]}},
                ]}}}}, rpc_id=3)
                payload = json.loads(res["result"]["content"][0]["text"])
                assert payload["status"] == "completed", payload
                reply = "Đã tìm theo hình ảnh và hội thoại ASR rồi chấm lại ngữ nghĩa."
                print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "ACTIVE", "text_delta": reply}}}}), flush=True)
                print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": reply}}}}), flush=True)

            elif MODE == "deep":
                assert set(tool_names) == {{"search", "overview", "inspect", "surrounding", "shortlist"}}, tool_names
                res = mcp_call("tools/call", {{"name": "search", "arguments": {{"plans": [
                    {{"label": "Semantic Search · Red car", "mode": "semantic", "query": "red car", "top_k": 6}},
                ]}}}}, rpc_id=3)
                payload = json.loads(res["result"]["content"][0]["text"])
                pool_id = payload["pools"][0]["pool_id"]
                ov = mcp_call("tools/call", {{"name": "overview", "arguments": {{"pool_id": pool_id, "pages": [1]}}}}, rpc_id=4)
                ov_content = ov["result"]["content"]
                ov_data = json.loads(ov_content[0]["text"])
                assert ov_data["sheet_count"] == 1 and "_images" not in ov_data, ov_data
                assert len(ov_content) == 2 and ov_content[1]["type"] == "image" and ov_content[1]["mimeType"] == "image/jpeg", ov_content
                ins = mcp_call("tools/call", {{"name": "inspect", "arguments": {{"pool_id": pool_id, "ranks": [1, 2]}}}}, rpc_id=5)
                assert not ins["result"]["isError"] and ins["result"]["content"][1]["type"] == "image", ins
                sur = mcp_call("tools/call", {{"name": "surrounding", "arguments": {{"pool_id": pool_id, "ranks": [1], "radius": 2, "goal": "check before and after"}}}}, rpc_id=6)
                assert not sur["result"]["isError"] and sur["result"]["content"][1]["type"] == "image", sur
                sl = mcp_call("tools/call", {{"name": "shortlist", "arguments": {{"picks": [{{"pool_id": pool_id, "ranks": [1], "potential": "strong"}}]}}}}, rpc_id=7)
                assert not sl["result"]["isError"], sl
                reply = "Ảnh #1 khớp rõ nhất cảnh chiếc xe đỏ sau khi đối chiếu overview, inspect và surrounding."
                print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "DONE", "text_delta": reply}}}}), flush=True)
                print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": reply}}}}), flush=True)

            elif MODE == "reuse":
                # Keep stdin open across multiple turns and echo PID + whether System instructions were sent
                while True:
                    line = first_line if first_line is not None else sys.stdin.readline()
                    first_line = None
                    if not line:
                        break
                    content = json.loads(line)["message"]["content"]
                    has_sys = "System instructions:" in content
                    reply = f"pid={{os.getpid()}} sys={{has_sys}}"
                    print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "DONE", "text_delta": reply}}}}), flush=True)
                    print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": reply}}}}), flush=True)

            elif MODE == "deep_resume":
                res = mcp_call("tools/call", {{"name": "search", "arguments": {{"plans": [
                    {{"label": "Semantic Search · Red car", "mode": "semantic", "query": "red car", "top_k": 4}},
                ]}}}}, rpc_id=3)
                pool_id = json.loads(res["result"]["content"][0]["text"])["pools"][0]["pool_id"]
                # End first turn without calling shortlist -> triggers unfinished_selection resume
                print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "DONE", "text_delta": "Preliminary text"}}}}), flush=True)
                print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": "Preliminary text"}}}}), flush=True)
                # Read follow-up turn on same stdin
                second_line = sys.stdin.readline()
                assert "shortlist" in json.loads(second_line)["message"]["content"]
                sl = mcp_call("tools/call", {{"name": "shortlist", "arguments": {{"picks": [{{"pool_id": pool_id, "ranks": [1], "potential": "plausible"}}]}}}}, rpc_id=4)
                assert not sl["result"]["isError"], sl
                final_reply = "Đã chốt ảnh #1 sau khi đối chiếu ứng viên."
                print(json.dumps({{"event": "step_update", "step_update": {{"step_type": "agent_response", "state": "DONE", "text_delta": final_reply}}}}), flush=True)
                print(json.dumps({{"event": "result", "result": {{"status": "SUCCESS", "response": final_reply}}}}), flush=True)
            """
        ),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    if os.name == "nt":
        wrapper = directory / "fake_agy.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return wrapper
    return script


def _build_mock_data(root: Path) -> None:
    folder = root / "keyframes" / "V3C" / "00001"
    folder.mkdir(parents=True, exist_ok=True)
    for frame in range(1, 9):
        Image.new("RGB", (64, 48), (220, 40 * (frame % 4), 30)).save(folder / f"{frame:06d}.jpg")
    maps = root / "map_data" / "map_keyframe" / "V3C"
    maps.mkdir(parents=True, exist_ok=True)
    lines = ["keyframe_id,video_id,frame_idx,timestamp_sec,fps"]
    for frame in range(1, 9):
        lines.append(f"{frame},00001,{frame * 25},{float(frame)},25.0")
    (maps / "00001.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


class AntigravityBridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_parse_agy_models_and_resolve_slug(self):
        output = (
            "gemini-4-neon-xhigh    Gemini Neon (XHigh)\n"
            "gemini-4-neon-high     Gemini Neon (High)\n"
            "gemini-4-neon-low      Gemini Neon (Low)\n"
            "gemini-helium-high     Gemini Helium (High)\n"
            "gemini-helium-medium   Gemini Helium (Medium)\n"
            "gemini-4-hydrogen-high Gemini Hydrogen (High)\n"
            "gemini-4-hydrogen-low  Gemini Hydrogen (Low)\n"
        )
        models = parse_agy_models(output)
        self.assertEqual([m["model"] for m in models], ["gemini-4-neon", "gemini-helium", "gemini-4-hydrogen"])
        self.assertEqual(models[0]["default_reasoning_effort"], "low")
        self.assertFalse(models[0]["default"])
        self.assertFalse(models[1]["default"])
        self.assertTrue(models[2]["default"])
        self.assertEqual(models[2]["default_reasoning_effort"], "low")
        self.assertEqual(
            [e["reasoningEffort"] for e in models[0]["supported_reasoning_efforts"]],
            ["low", "high", "xhigh"],
        )
        self.assertEqual(resolve_model_args("gemini-4-neon", "xhigh"), ["--model", "gemini-4-neon-xhigh"])
        self.assertEqual(resolve_model_args("gemini-helium", "medium"), ["--model", "gemini-helium-medium"])
        self.assertEqual(resolve_model_args("gemini-4-hydrogen", "low"), ["--model", "gemini-4-hydrogen-low"])

    async def test_antigravity_status_with_fake_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = _write_fake_agy(Path(tmp), "fast")
            with patch.dict(os.environ, {"ANTIGRAVITY_BIN": str(fake)}):
                status = await antigravity_status(Path(tmp))
            self.assertTrue(status["available"])
            self.assertEqual(status["auth_type"], "google_oauth")
            self.assertEqual(len(status["models"]), 2)

    def _run_mock_chat(self, mode: str, depth: str):
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "data"
            _build_mock_data(data_root)
            fake = _write_fake_agy(tmp_path, mode)
            env = {
                "MOCK_DATA_ROOT": str(data_root),
                "MOCK_MEDIA_SOURCE": "local",
                "MOCK_VIDEO_IDS": "",
                "MOCK_DATASETS": "v3c",
                "SEARCH_STATE_ROOT": str(tmp_path / "state"),
                "ANTIGRAVITY_BIN": str(fake),
            }
            with patch.dict(os.environ, env):
                import mock_server
                import src.api.routers.plans as plans_mod
                plans_mod.ROOT = tmp_path / "state"
                importlib.reload(mock_server)
                with TestClient(mock_server.app) as client:
                    status = client.get("/api/agent/status").json()
                    self.assertTrue(status["antigravity"]["available"])
                    resp = client.post(
                        "/api/agent/chat",
                        json={
                            "message": "Tìm cảnh xe đỏ",
                            "dataset": "v3c",
                            "provider": "antigravity",
                            "depth": depth,
                            "model": "gemini-4-neon",
                            "reasoning_effort": "high",
                        },
                    )
                    self.assertEqual(resp.status_code, 200, resp.text)
                    events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
                    return events

    def test_fast_search_e2e_with_asr_visual_pipeline(self):
        events = self._run_mock_chat("fast", "fast")
        types = [e["type"] for e in events]
        self.assertIn("plans", types)
        pools = [e for e in events if e["type"] == "pool"]
        self.assertEqual(len(pools), 2)
        self.assertTrue(all(p["status"] == "completed" for p in pools))
        text = "".join(e["text"] for e in events if e["type"] == "delta")
        self.assertIn("ASR", text)

    def test_deep_search_e2e_overview_inspect_surrounding_shortlist(self):
        events = self._run_mock_chat("deep", "deep")
        tool_names = [e["name"] for e in events if e["type"] == "tool_start"]
        self.assertEqual(tool_names, ["search", "overview", "inspect", "surrounding", "shortlist"])
        final_pools = [e for e in events if e["type"] == "pool" and e.get("final")]
        self.assertEqual(len(final_pools), 1)
        self.assertEqual(final_pools[0]["plan"]["label"], "Final Picks")
        self.assertEqual(len(final_pools[0]["results"]), 1)

    def test_deep_search_auto_resumes_when_shortlist_omitted(self):
        events = self._run_mock_chat("deep_resume", "deep")
        self.assertTrue(any(e.get("type") == "delta" and e.get("replace") for e in events))
        final_pools = [e for e in events if e["type"] == "pool" and e.get("final")]
        self.assertEqual(len(final_pools), 1)
        self.assertEqual(len(final_pools[0]["results"]), 1)

    def test_idle_session_reused_across_turns(self):
        import importlib
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "data"
            _build_mock_data(data_root)
            fake = _write_fake_agy(tmp_path, "reuse")
            env = {
                "MOCK_DATA_ROOT": str(data_root),
                "MOCK_MEDIA_SOURCE": "local",
                "MOCK_VIDEO_IDS": "",
                "MOCK_DATASETS": "v3c",
                "SEARCH_STATE_ROOT": str(tmp_path / "state"),
                "ANTIGRAVITY_BIN": str(fake),
            }
            with patch.dict(os.environ, env):
                import mock_server
                import src.api.routers.plans as plans_mod
                plans_mod.ROOT = tmp_path / "state"
                importlib.reload(mock_server)
                with TestClient(mock_server.app) as client:
                    r1 = client.post(
                        "/api/agent/chat",
                        json={"message": "Turn 1", "dataset": "v3c", "provider": "antigravity", "depth": "fast"},
                    )
                    self.assertEqual(r1.status_code, 200, r1.text)
                    ev1 = [json.loads(line) for line in r1.text.splitlines() if line.strip()]
                    sid = ev1[0]["session_id"]
                    t1 = "".join(e["text"] for e in ev1 if e["type"] == "delta")
                    r2 = client.post(
                        "/api/agent/chat",
                        json={"session_id": sid, "message": "Turn 2", "dataset": "v3c", "provider": "antigravity", "depth": "fast"},
                    )
                    self.assertEqual(r2.status_code, 200, r2.text)
                    ev2 = [json.loads(line) for line in r2.text.splitlines() if line.strip()]
                    t2 = "".join(e["text"] for e in ev2 if e["type"] == "delta")
                    self.assertIn("sys=True", t1)
                    self.assertIn("sys=False", t2)
                    self.assertEqual(t1.split()[0], t2.split()[0])

    async def test_static_caps_dedup_and_image_rotation(self):
        import src.antigravity_bridge as bridge
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake = _write_fake_agy(tmp_path, "reuse")
            with patch.dict(os.environ, {"ANTIGRAVITY_BIN": str(fake)}):
                class CapsTools:
                    dataset = "v3c"
                    video_ids = None
                    session_key = "caps-rotation-test"
                    reasoning_effort = "low"
                    def __init__(self, pool_id):
                        self._pool_id = pool_id
                    def specs(self):
                        return [{"name": "search", "description": "mock", "inputSchema": {"type": "object", "properties": {}}}]
                    def context(self):
                        return {
                            "modes": ["semantic"],
                            "object_labels": ["person", "car"],
                            "coverage": {"asr": {"videos": 1}},
                            "referenceable_pools": [{"id": self._pool_id}],
                        }

                # First turn sends full capabilities
                out1 = [e async for e in bridge.stream_antigravity(tmp_path, CapsTools("p1"), "t1", [], None)]
                t1 = "".join(e["text"] for e in out1 if e["type"] == "delta")
                self.assertIn("sys=True", t1)
                pid1 = t1.split()[0]

                # Second turn changes only dynamic field -> reused session, static_caps unchanged
                key = (bridge.asyncio.get_running_loop(), str(tmp_path), "caps-rotation-test")
                self.assertIn(key, bridge._IDLE_SESSIONS)
                session, _ = bridge._IDLE_SESSIONS[key]
                self.assertEqual(session.static_caps["object_labels"], ["person", "car"])

                # Simulate reaching image rotation threshold
                session.images_sent = bridge._MAX_IMAGES_PER_SESSION
                out2 = [e async for e in bridge.stream_antigravity(tmp_path, CapsTools("p2"), "t2", [], None)]
                t2 = "".join(e["text"] for e in out2 if e["type"] == "delta")
                self.assertIn("sys=True", t2)
                self.assertNotEqual(pid1, t2.split()[0])
                await bridge.close_idle_sessions()

    async def test_stream_omits_unchanged_static_caps_on_reuse(self):
        import src.antigravity_bridge as bridge
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            captured = []
            orig_build = bridge._build_prompt
            def spy_build(tools, message, history, context_payload, image_files, *, reused=False):
                captured.append((reused, context_payload))
                return orig_build(tools, message, history, context_payload, image_files, reused=reused)
            fake = _write_fake_agy(tmp_path, "reuse")
            with patch.dict(os.environ, {"ANTIGRAVITY_BIN": str(fake)}), patch.object(bridge, "_build_prompt", spy_build):
                class CapsTools:
                    dataset = "v3c"
                    video_ids = None
                    session_key = "static-dedup-test"
                    reasoning_effort = "low"
                    def __init__(self, pool_id):
                        self._pool_id = pool_id
                    def specs(self):
                        return [{"name": "search", "description": "mock", "inputSchema": {"type": "object", "properties": {}}}]
                    def context(self):
                        return {
                            "modes": ["semantic"],
                            "object_labels": ["person", "car"],
                            "referenceable_pools": [{"id": self._pool_id}],
                        }
                _ = [e async for e in bridge.stream_antigravity(tmp_path, CapsTools("p1"), "t1", [], None)]
                _ = [e async for e in bridge.stream_antigravity(tmp_path, CapsTools("p2"), "t2", [], None)]
                self.assertFalse(captured[0][0])
                self.assertIn("object_labels", captured[0][1]["capabilities"])
                self.assertTrue(captured[1][0])
                self.assertNotIn("object_labels", captured[1][1]["capabilities"])
                self.assertEqual(captured[1][1]["capabilities"]["referenceable_pools"], [{"id": "p2"}])
                await bridge.close_idle_sessions()
