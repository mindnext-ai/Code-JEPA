"""Clone & Harvest Top Open-Source GitHub Frontend & Backend Repos to Scale Up True-JEPA & Code-JEPA V4.

Frontend repos (pure static self-contained HTML/CSS/JS/SVG — zero npm build needed!):
  1. bradtraversy/50projects50days  (38k+ stars: 50 completely distinct real frontend mini-apps)
  2. StartBootstrap/startbootstrap-sb-admin-2 (12k+ stars: real multi-page enterprise admin dashboard)
  3. StartBootstrap/startbootstrap-agency     (real marketing landing page)
  4. StartBootstrap/startbootstrap-clean-blog (real editorial blog layout)
  5. gabrielecirulli/2048                     (12k+ stars: classic web game UI)
  6. StartBootstrap/startbootstrap-freelancer (real portfolio grid UI)

Backend/Systems security & concurrency repos (for Code-JEPA V4 5-Head expansion):
  7. redis/redis   (C systems, memory, concurrency, networking, security)
  8. django/django (Python web security, ORM/SQL, auth, CSRF, middleware)
"""

from __future__ import annotations

import concurrent.futures
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from harvest_omni_corpus import OMNI_DIR, RepoTarget, harvest_code_repo  # noqa: E402

UI_CACHE_DIR = REPO_ROOT / "data" / "_github_ui_repos"
UI_CACHE_DIR.mkdir(parents=True, exist_ok=True)

FRONTEND_REPOS: list[tuple[str, str, int]] = [
    ("bradtraversy__50projects50days", "https://github.com/bradtraversy/50projects50days.git", 1),
    ("startbootstrap__sb-admin-2", "https://github.com/StartBootstrap/startbootstrap-sb-admin-2.git", 1),
    ("startbootstrap__agency", "https://github.com/StartBootstrap/startbootstrap-agency.git", 1),
    ("startbootstrap__clean-blog", "https://github.com/StartBootstrap/startbootstrap-clean-blog.git", 1),
    ("startbootstrap__freelancer", "https://github.com/StartBootstrap/startbootstrap-freelancer.git", 1),
    ("gabrielecirulli__2048", "https://github.com/gabrielecirulli/2048.git", 1),
    ("mdn__css-examples", "https://github.com/mdn/css-examples.git", 1),
]

BACKEND_EXPAND_REPOS: list[RepoTarget] = [
    RepoTarget("redis__redis", "https://github.com/redis/redis.git", "c", 1400),
    RepoTarget("django__django", "https://github.com/django/django.git", "python", 1400),
]


def _direct_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k.upper() not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")}


def clone_ui_repo(slug: str, url: str, depth: int) -> dict:
    dst = UI_CACHE_DIR / slug
    t0 = time.time()
    if dst.exists() and (dst / ".git").exists() and len(list(dst.rglob("*.html"))) > 0:
        htmls = list(dst.rglob("*.html"))
        return {"slug": slug, "ok": True, "cached": True, "html_files": len(htmls), "sec": 0.0}
    shutil.rmtree(dst, ignore_errors=True)
    for use_direct in (True, False):
        cmd = (
            ["git", "-c", "http.proxy=", "-c", "https.proxy=", "clone", "--single-branch", f"--depth={depth}", "--filter=blob:limit=512k", url, str(dst)]
            if use_direct
            else ["git", "clone", "--single-branch", f"--depth={depth}", "--filter=blob:limit=512k", url, str(dst)]
        )
        proc = subprocess.run(
            cmd,
            env=_direct_env() if use_direct else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=90.0,
            check=False,
        )
        if proc.returncode == 0:
            htmls = list(dst.rglob("*.html"))
            return {"slug": slug, "ok": True, "cached": False, "html_files": len(htmls), "sec": round(time.time() - t0, 1)}
        shutil.rmtree(dst, ignore_errors=True)
        time.sleep(1.5)
    return {"slug": slug, "ok": False, "error": proc.stderr.decode("utf-8", errors="replace")[:260]}


def main() -> None:
    print("=== [1/2] Cloning 6 Top Open-Source Frontend UI GitHub Repos (parallel) ===", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(clone_ui_repo, s, u, d) for s, u, d in FRONTEND_REPOS]
        for f in futs:
            print(" ", f.result(), flush=True)

    print("\n=== [2/2] Cloning & Harvesting Top Open-Source Backend Security/Systems Repos (redis + django) ===", flush=True)
    for tgt in BACKEND_EXPAND_REPOS:
        out_p = OMNI_DIR / f"{tgt.slug}.jsonl"
        res = harvest_code_repo(tgt, out_p)
        print(" ", res, flush=True)


if __name__ == "__main__":
    main()
