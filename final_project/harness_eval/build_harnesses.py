"""Build the two harnesses we compare, from ONE NanoAgent checkout (our minhash-dedup branch):

    nanoagent-base     NanoAgent's reference task-tools harness, unchanged: both of our changes are off.
    nanoagent-stop     the same files, run with --stop-after-submit: the run ends once `submit` succeeds.
    nanoagent-minhash  the same files, run with --dedup: the MinHash redundancy filter is on.

Both are NanoAgent's own reference harness (src/nanoagent/uploaded/reference_harnesses/nanoagent, assembled by its
assemble.py from the checkout), so the agent loop, prompts, tools, model client and limits are byte-for-byte the same;
the only difference is the flag in harness.yaml's run argv (and the harness's name and version). Each is written as a folder to upload (rush.harness.v1).

    uv run python ../../harness_eval/build_harnesses.py --nanoagent . --out ../../harness_eval/build
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path

VARIANTS = {"nanoagent-base": [], "nanoagent-stop": ["--stop-after-submit"], "nanoagent-minhash": ["--dedup"]}

FLAG = '''import os
import sys

# harness_eval/build_harnesses.py: run.argv's flags turn our two changes on (nanoagent.core.dedup), and nothing else differs.
os.environ["NANOAGENT_DEDUP"] = "1" if "--dedup" in sys.argv[1:] else "0"
os.environ["NANOAGENT_STOP_AFTER"] = "submit" if "--stop-after-submit" in sys.argv[1:] else ""
'''

STATS = '''    if result.dedup is not None:  # harness_eval: what the MinHash filter did, kept in the attempt's terminal recording
        import json as _json
        import sys as _sys

        print("[nanoagent dedup] " + _json.dumps(result.dedup, sort_keys=True), file=_sys.stderr, flush=True)
'''


def folder_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def build(nanoagent: Path, out: Path) -> list[Path]:
    here = nanoagent / "src" / "nanoagent" / "uploaded" / "reference_harnesses" / "nanoagent"
    spec = importlib.util.spec_from_file_location("assemble", here / "assemble.py")
    assemble = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(assemble)
    built = []
    for name, flags in VARIANTS.items():
        folder = assemble.assemble(out / name)
        if not (folder / "nanoagent" / "core" / "dedup.py").is_file():
            raise SystemExit(f"{nanoagent} has no nanoagent/core/dedup.py: check out the minhash-dedup branch first")
        main = folder / "main.py"
        text = main.read_text()
        main.write_text(text.replace("import asyncio\n", FLAG + "import asyncio\n", 1))
        work = folder / "taskharness" / "work.py"
        text = work.read_text()
        anchor = "    if submit.output is not None:\n        return Outcome(submit.output, None)\n"
        if anchor not in text:
            raise SystemExit("taskharness/work.py changed upstream: update STATS's anchor in build_harnesses.py")
        work.write_text(text.replace(anchor, STATS + anchor, 1))
        manifest = folder / "harness.yaml"
        text = manifest.read_text()
        text = re.sub(r"(?m)^name: .*$", f"name: {name}", text)
        text = re.sub(r"(?m)^run:\n  argv: .*$", "run:\n  argv: " + json.dumps(["python", "/harness/main.py", *flags]), text)
        # A changed harness needs a new version (409 harness_version_taken): the content's digest, as the reference's is.
        text = re.sub(r"(?m)^version: .*$", 'version: "0"', text)
        manifest.write_text(text)
        version = folder_digest(folder)
        manifest.write_text(re.sub(r'(?m)^version: "0"$', f'version: "{version}"', manifest.read_text()))
        print(f"{name}@{version}: {folder}")
        built.append(folder)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nanoagent", required=True, help="the nanoagent/ folder of the checkout (holds src/nanoagent)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(Path(args.nanoagent).resolve(), Path(args.out).resolve())


if __name__ == "__main__":
    main()
