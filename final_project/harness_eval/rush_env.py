"""Print `export` lines that point NanoAgent's benchmark scripts at the RUSH that RUSH Lab on this computer is signed in to.

    eval "$(uv run python ../../harness_eval/rush_env.py)"

It reads RUSH Lab's own connection (its site and runner-credentials.json, as `nanoagent harness` does) and the workspace your
plugins are installed in. The token stays in this shell's environment: never paste it anywhere.
"""

from __future__ import annotations

import shlex

import httpx

from nanoagent.cli.harness import app_data, checked, connection, find_lab

PLUGIN = "retrieval-metrics-auditor"  # any of ours: it names the workspace they are installed in


def main() -> None:
    _, site, token = connection(find_lab(app_data()))
    with httpx.Client(base_url=site, headers={"Authorization": f"Bearer {token}", "Origin": site}, timeout=60.0) as rush:
        found = []
        for workspace in checked(rush.get("/api/workspaces"))["workspaces"]:
            apps = checked(rush.get(f"/api/workspaces/{workspace['id']}/apps"))["apps"]
            if any(app["id"] == PLUGIN for app in apps):
                found.append(workspace["id"])
    if len(found) != 1:
        raise SystemExit(f"rush_env: {PLUGIN} is installed in {len(found)} workspaces; install it in exactly one")
    for name, value in (("RUSH_BASE_URL", site), ("RUSH_WORKSPACE_ID", found[0]), ("RUSH_SESSION_TOKEN", token)):
        print(f"export {name}={shlex.quote(value)}")


if __name__ == "__main__":
    main()
