"""Live probe against HF Inference Providers.

Spends real credits — a few thousandths of a cent. Run it after changing roles
or when a consumer reports failures, to tell "HF is down / model went cold"
apart from "our gateway is broken".

    .\\.venv\\Scripts\\python.exe scripts\\probe_hf.py
"""

import asyncio
import sys

sys.path.insert(0, ".")

from app import remote
from app.registry import REMOTE_ROLES


async def main() -> int:
    failures = 0

    try:
        catalogue = await remote.list_models()
    except remote.RemoteError as e:
        print(f"FAIL  catalogue unreachable: {e}")
        return 1

    priced = sum(
        1
        for m in catalogue.get("data", [])
        if any((p.get("pricing") or {}) for p in (m.get("providers") or []))
    )
    print(f"catalogue: {len(catalogue.get('data', []))} models, {priced} with pricing\n")

    for role, model_id in REMOTE_ROLES.items():
        if role == "embed":
            try:
                vecs, served, _ = await remote.embed(model_id, ["ping"])
                print(f"OK    {role:10s} {model_id} -> {len(vecs)}x{len(vecs[0])} dims")
            except remote.RemoteError as e:
                failures += 1
                print(f"FAIL  {role:10s} {model_id} -> {e}")
            continue

        try:
            text, served, p_tok, c_tok = await remote.chat(
                model_id, [{"role": "user", "content": "Reply with: ok"}], 8, 0.0, 1.0
            )
            note = "" if served == model_id else f"  (served as {served})"
            print(f"OK    {role:10s} {model_id} -> {text.strip()[:20]!r} {p_tok}+{c_tok}tok{note}")
        except remote.RemoteError as e:
            failures += 1
            print(f"FAIL  {role:10s} {model_id} -> {e}")

    print()
    if failures:
        print(f"{failures} role(s) failing — check `hf models list --warm` for replacements")
    else:
        print("all roles live")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
