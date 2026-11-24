"""Publish one benchmark on RUSH: a plugin's cases (harness_eval/cases/<plugin>.yaml) at its latest published version.

It does what NanoAgent's examples/uploaded_benchmark/step1_publish_benchmark.py does, minus one thing: that step installs the
downloaded plugin inside macOS's sandbox-exec, where uv cannot run git (needed for the plugin's slimconfig dependency), so it fails
on a Mac with Xcode's git. These are our own plugins, so this installs them with plain `uv sync`. The model and endpoint are the
server's one, pinned on every benchmark, so there is no model to choose.

    uv run python ../../harness_eval/publish.py --plugin retrieval-metrics-auditor --name astra --out <folder for benchmark.json>

Needs RUSH_BASE_URL, RUSH_WORKSPACE_ID and RUSH_SESSION_TOKEN (rush_env.py).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

from nanoagent.plugin import load_manifest
from nanoagent.uploaded.case_sets import derive_case_set, parse_case_file
from nanoagent.uploaded.client import BenchmarkClient

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plugin", required=True)
    parser.add_argument("--version", default="latest", help="the published version the benchmark is tied to; latest: the marketplace's")
    parser.add_argument("--name", required=True, help="the benchmark's name (unique per plugin version)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    case_file = HERE / "cases" / f"{args.plugin}.yaml"
    cases = parse_case_file(case_file.read_text(encoding="utf-8"))

    with BenchmarkClient(os.environ["RUSH_BASE_URL"], os.environ["RUSH_WORKSPACE_ID"], os.environ["RUSH_SESSION_TOKEN"]) as client:
        data = client.download_package(args.plugin)
        sha256 = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory(prefix="harness-eval-plugin-") as unpacked:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                archive.extractall(unpacked, filter="data")
            root = Path(unpacked, args.plugin)
            env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
            subprocess.run(["uv", "sync", "--frozen", "--no-dev", "--quiet"], cwd=root, env=env, check=True)
            manifest = load_manifest(root)
            if args.version != "latest" and manifest.version != args.version:
                raise SystemExit(f"the marketplace's {args.plugin} is {manifest.version}, not {args.version}")
            publication = derive_case_set(args.name, cases, manifest, sha256, args.timeout, case_file.parent)
        publication |= {"limits": {}}
        created, benchmark = client.publish_benchmark(publication)
    print(f"{'published' if created else 'already published'} benchmark {benchmark['benchmark_id']} "
          f"({args.plugin} {manifest.version}, {len(publication['cases'])} cases)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    public = {key: value for key, value in publication.items() if key != "private"}
    public["cases"] = [{**case, "fixtures": case.get("fixtures") and {**case["fixtures"], "archive": None}} for case in public["cases"]]
    (out / "benchmark.json").write_text(json.dumps(
        {"plugin_version": manifest.version, "created": created, "benchmark": benchmark, "publication": public}, indent=2))


if __name__ == "__main__":
    main()
