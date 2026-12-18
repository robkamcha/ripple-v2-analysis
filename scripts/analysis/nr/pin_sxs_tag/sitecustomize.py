"""Pin the SXS catalogue tag so sxs.load never calls api.github.com.

sxscatalog's Simulations.load asks GitHub for the latest catalogue release once per Python
process, even when every file it needs is in ~/.cache/sxs; that is one unauthenticated API call
(60/h per IP) per worker.  Active only when SXS_PIN_TAG is set (e.g. v3.0.0, which must be the
tag of a simulations_<tag>.bz2 already in the cache).  Picked up by spawned workers because it
is imported at interpreter start-up from PYTHONPATH.
"""
import os

_tag = os.environ.get("SXS_PIN_TAG")
if _tag:
    try:
        from sxscatalog.simulations.simulations import Simulations

        Simulations.get_latest_release = classmethod(
            lambda cls: {"tag_name": _tag, "published_at": "pinned via SXS_PIN_TAG"}
        )
    except Exception as exc:  # never break interpreter start-up
        print(f"sitecustomize: could not pin SXS tag: {exc!r}")
