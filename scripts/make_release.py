"""Bundle code + configs + results for a Zenodo upload (Phase J6).

Creates dist/arena-<commit>.zip with: the git-tracked source at HEAD (`git archive`), the run
directory's results (units, tables, figures, hypotheses, CSVs; not the SQLite/Parquet stores, which
are rebuilt from the units), outputs/paper_v2/{tables,figures,artifact.json}, and MANIFEST.sha256.

Usage: python scripts/make_release.py [--run outputs/paper_v2/fast] [--dist dist]
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

SKIP = {".db", ".parquet", ".tmp"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=Path, default=Path("outputs/paper_v2/fast"))
    p.add_argument("--dist", type=Path, default=Path("dist"))
    a = p.parse_args(argv)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    a.dist.mkdir(parents=True, exist_ok=True)
    src_zip = a.dist / f"arena-src-{commit}.zip"
    subprocess.run(["git", "archive", "--format=zip", "-o", str(src_zip), "HEAD"], check=True)
    out = a.dist / f"arena-{commit}.zip"
    manifest = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(src_zip, f"source/{src_zip.name}")
        roots = [a.run] + [Path("outputs/paper_v2") / x for x in ("tables", "figures", "artifact.json", "baselines", "ablations")]
        for root in roots:
            files = [root] if root.is_file() else sorted(f for f in root.rglob("*") if f.is_file()) if root.exists() else []
            for f in files:
                if f.suffix in SKIP or "work" in f.parts:
                    continue
                z.write(f, f"results/{f.as_posix()}")
                manifest.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  results/{f.as_posix()}")
        z.writestr("MANIFEST.sha256", "\n".join(manifest) + "\n")
    src_zip.unlink()
    print(f"wrote {out} ({out.stat().st_size / 2**20:.1f} MiB, {len(manifest)} result files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
