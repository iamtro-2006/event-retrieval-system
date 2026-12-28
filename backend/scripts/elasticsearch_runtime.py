"""Owned Elasticsearch process and portable prebuilt-index snapshot transport."""

from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import time

import httpx
import yaml

log = logging.getLogger("ers.elasticsearch")

ES_VERSION = "8.18.0"
REPOSITORY = "ers_prebuilt"
SNAPSHOT = "retrieval"


def es_command(home, repository):
    home, repository = Path(home).resolve(), Path(repository).resolve()
    repository.mkdir(parents=True, exist_ok=True)
    (home / "config/elasticsearch.yml").write_text(
        yaml.safe_dump(
            {
                "cluster.name": "ers-prebuilt",
                "node.name": "notebook",
                "network.host": "127.0.0.1",
                "http.port": 9200,
                "discovery.type": "single-node",
                "xpack.security.enabled": False,
                "xpack.ml.enabled": False,
                "path.repo": [str(repository)],
            }
        ),
        encoding="utf-8",
    )
    command = [str(home / "bin/elasticsearch")]
    if os.getuid() == 0:
        import pwd

        try:
            user = pwd.getpwnam("erselastic")
        except KeyError:
            log.info("Creating system user erselastic...")
            subprocess.run(
                ["useradd", "--system", "--no-create-home", "erselastic"], check=True
            )
            user = pwd.getpwnam("erselastic")
        # Keep ownership marker inside ES_HOME so snapshot repository stays untouched.
        marker = home / ".ers-chown.json"
        try:
            state = json.loads(marker.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError, OSError):
            state = {}
        changed = False
        for folder in (home, repository):
            stat_info = folder.stat()
            key = str(folder)
            recorded = state.get(key)
            if (
                isinstance(recorded, dict)
                and recorded.get("uid") == user.pw_uid
                and recorded.get("ino") == stat_info.st_ino
                and stat_info.st_uid == user.pw_uid
            ):
                log.info("Ownership already set for %s; skipping chown -R", folder)
                continue
            started = time.perf_counter()
            log.info("Changing owner of %s to erselastic (chown -R)...", folder)
            subprocess.run(["chown", "-R", "erselastic", str(folder)], check=True)
            log.info(
                "Changed owner of %s in %.1fs", folder, time.perf_counter() - started
            )
            state[key] = {"uid": user.pw_uid, "ino": stat_info.st_ino}
            changed = True
        if changed:
            tmp_marker = marker.with_suffix(marker.suffix + ".tmp")
            tmp_marker.write_text(json.dumps(state), encoding="utf-8")
            tmp_marker.replace(marker)
        command = ["runuser", "-u", "erselastic", "--", *command]
    return command, {**os.environ, "ES_JAVA_OPTS": "-Xms512m -Xmx512m"}


@contextmanager
def local_elasticsearch(home, repository):
    command, env = es_command(home, repository)
    with httpx.Client(base_url="http://127.0.0.1:9200", timeout=5) as client:
        try:
            client.get("/").raise_for_status()
        except httpx.HTTPError:
            pass
        else:
            raise RuntimeError(
                "Port 9200 already serves Elasticsearch; stop that service before preparing a bundle"
            )
        process = subprocess.Popen(command, env=env, start_new_session=True)
        try:
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError("Elasticsearch exited; see console logs")
                try:
                    client.get("/").raise_for_status()
                    break
                except httpx.HTTPError:
                    time.sleep(1)
            else:
                raise TimeoutError("Elasticsearch did not start")
            yield
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def request(client, method, path, **kwargs):
    response = client.request(method, path, **kwargs)
    response.raise_for_status()
    return response.json()


def export_snapshot(repository, names, client=None):
    if client is None:
        with httpx.Client(base_url="http://127.0.0.1:9200", timeout=3600) as owned:
            return export_snapshot(repository, names, owned)
    if request(client, "GET", "/")["version"]["number"] != ES_VERSION:
        raise RuntimeError("Elasticsearch version differs from the bundle profile")
    counts = {}
    for name in names:
        request(client, "POST", f"/{name}/_refresh")
        counts[name] = request(client, "GET", f"/{name}/_count")["count"]
    request(
        client,
        "PUT",
        f"/_snapshot/{REPOSITORY}",
        json={"type": "fs", "settings": {"location": str(Path(repository).resolve())}},
    )
    prior = client.get(f"/_snapshot/{REPOSITORY}/{SNAPSHOT}")
    if prior.status_code != 404:
        prior.raise_for_status()
        request(client, "DELETE", f"/_snapshot/{REPOSITORY}/{SNAPSHOT}")
    snapshot = request(
        client,
        "PUT",
        f"/_snapshot/{REPOSITORY}/{SNAPSHOT}",
        params={"wait_for_completion": "true"},
        json={
            "indices": ",".join(names),
            "include_global_state": False,
            "partial": False,
        },
    )["snapshot"]
    if snapshot["state"] != "SUCCESS" or snapshot["shards"]["failed"]:
        raise RuntimeError(f"Elasticsearch snapshot incomplete: {snapshot}")
    return {"version": ES_VERSION, "name": SNAPSHOT, "indices": counts}


def restore_snapshot(data, es_home, manifest, client=None):
    """Load existing Lucene indexes, never bulk index source JSON at host startup."""
    if client is None:
        with httpx.Client(base_url="http://127.0.0.1:9200", timeout=3600) as owned:
            return restore_snapshot(data, es_home, manifest, owned)
    if manifest.get("repositories"):
        for dataset, snapshot in manifest["repositories"].items():
            if dataset not in ("v3c", "lhe", "mvk") or not snapshot["indices"] or not set(snapshot["indices"]) <= {f"ocr_{dataset}", f"objects_{dataset}"}:
                raise ValueError("Unexpected Elasticsearch dataset")
            restore_snapshot(data, es_home, {
                "bundle_id": manifest["bundle_id"], "elasticsearch": snapshot,
                "repository_dataset": dataset,
            }, client)
        return
    repository_path = Path(data) / "elasticsearch_snapshot"
    if manifest.get("repository_dataset") in ("v3c", "lhe", "mvk"):
        repository_path /= manifest["repository_dataset"]
    spec = manifest["elasticsearch"]
    if request(client, "GET", "/")["version"]["number"] != spec["version"]:
        raise RuntimeError(
            "Install the exact Elasticsearch version recorded in the bundle"
        )
    marker = Path(es_home) / "bundle-loaded.json"
    existing = []
    for name in spec["indices"]:
        response = client.head("/" + name)
        if response.status_code != 404:
            response.raise_for_status()
            existing.append(name)
    if existing:
        if (
            not marker.is_file()
            or json.loads(marker.read_text()) != manifest["bundle_id"]
            or set(existing) != set(spec["indices"])
        ):
            raise RuntimeError(
                "Elasticsearch contains another/incomplete bundle; use a fresh ES_HOME"
            )
    else:
        request(
            client,
            "PUT",
            f"/_snapshot/{REPOSITORY}",
            json={
                "type": "fs",
                "settings": {
                    "location": str(repository_path.resolve()),
                    "readonly": True,
                },
            },
        )
        result = request(
            client,
            "POST",
            f"/_snapshot/{REPOSITORY}/{spec['name']}/_restore",
            params={"wait_for_completion": "true"},
            json={
                "indices": ",".join(spec["indices"]),
                "include_global_state": False,
                "include_aliases": False,
                "index_settings": {"index.number_of_replicas": 0},
            },
        )
        if result.get("snapshot", {}).get("shards", {}).get("failed", 0):
            raise RuntimeError("Elasticsearch snapshot restore failed")
    # The HTTP listener can be ready while local primary shards are recovering.
    names = ",".join(spec["indices"])
    print(f"Waiting for Elasticsearch primary shards: {names}", flush=True)
    health = client.get(
        f"/_cluster/health/{names}",
        params={"wait_for_status": "yellow", "timeout": "120s"},
        timeout=130,
    )
    if health.status_code == 408 or (health.is_success and health.json().get("timed_out")):
        shards = client.get(f"/_cat/shards/{names}", params={"format": "json"}, timeout=5)
        raise RuntimeError(f"Elasticsearch recovery timed out after 120s: {shards.text[:1500]}")
    health.raise_for_status()
    for name, expected in spec["indices"].items():
        counts = request(client, "GET", f"/{name}/_count")
        if counts.get("_shards", {}).get("failed") or counts["count"] != expected:
            raise RuntimeError(f"Prebuilt Elasticsearch document count differs: {name}")
    tmp_marker = marker.with_suffix(marker.suffix + ".tmp")
    tmp_marker.write_text(json.dumps(manifest["bundle_id"]), encoding="utf-8")
    tmp_marker.replace(marker)
