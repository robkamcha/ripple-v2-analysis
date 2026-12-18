"""Print the version, and for git installs the commit, of the packages a PE run uses.

The cluster environments install jim, ripple, bilby and gwpy from the default branch,
which moves; this is what records which commit a given run actually got.
"""

import json
from importlib import metadata

PACKAGES = [
    "jimgw",
    "ripplegw",
    "bilby",
    "gwpy",
    "lalsuite",
    "jax",
    "jaxlib",
    "blackjax",
    "flowMC",
    "dynesty",
]

for name in PACKAGES:
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        print(f"{name:10s} not installed")
        continue
    line = f"{name:10s} {dist.version}"
    direct_url = dist.read_text("direct_url.json")
    if direct_url:
        commit = json.loads(direct_url).get("vcs_info", {}).get("commit_id")
        if commit:
            line += f"  (git {commit[:12]})"
    print(line)
