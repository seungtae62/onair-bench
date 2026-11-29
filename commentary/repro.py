"""Reproducibility records for a run directory: code snapshot, environment, file hashes, manifest."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
SNAPSHOT_GLOBS = ("*.py", "prompts/*.txt", "systems/*.py", "prompts/systems/*.txt", "pyproject.toml", "uv.lock")
NONDETERMINISM = (
    "Model replies are not regenerable bit-exactly: no temperature, top_p or seed is sent, and Gemini 3.x "
    "models served on Vertex / the Gemini API ignore sampling parameters, so re-sending the saved requests can "
    "return different text. Everything downstream of the saved raw responses (commentary lines, claims, scores) "
    "is deterministic and is re-derived by `run.py verify`. Media are bit-exact: stills are re-cut from the "
    "source MP4 with the recorded ffmpeg build and compared by sha256.")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# files from outside commentary/ that plugins import (systems/verifier_gated.py: the frozen claim extractor), copied
# into the snapshot under these names; a plugin prefers <code dir>/claims/ when it exists
EXTRA_CODE = {"claims/extract.py": "src/claims/extract.py", "claims/names.py": "src/claims/names.py"}


def code_files(code_dir=CODE_DIR):
    return sorted({p for g in SNAPSHOT_GLOBS for p in code_dir.glob(g) if p.is_file()})


def extra_code(code_dir=CODE_DIR):
    """{snapshot name: source path} of EXTRA_CODE that exist (project root = code_dir's parent)."""
    root = Path(code_dir).resolve().parent
    return {rel: root / src for rel, src in EXTRA_CODE.items() if (root / src).is_file()}


def code_hashes(code_dir=CODE_DIR):
    out = {str(p.relative_to(code_dir)): sha256_file(p) for p in code_files(code_dir)}
    out.update({rel: sha256_file(p) for rel, p in extra_code(code_dir).items()})
    return out


def snapshot_code(dest, code_dir=CODE_DIR):
    """Copy the generator code, prompts, pyproject.toml and uv.lock to dest with a SHA256SUMS file."""
    hashes, extra = code_hashes(code_dir), extra_code(code_dir)
    for rel in hashes:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(extra.get(rel, code_dir / rel), dest / rel)
    (dest / "SHA256SUMS").write_text("".join(f"{h}  {rel}\n" for rel, h in sorted(hashes.items())))
    return hashes


def read_sums(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        h, _, rel = line.partition("  ")
        out[rel] = h
    return out


def pip_freeze():
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    try:
        p = subprocess.run([uv, "pip", "freeze", "--python", sys.executable], check=False, capture_output=True,
                           text=True, cwd=CODE_DIR, timeout=60)
        return p.stdout if p.returncode == 0 else f"unavailable: {p.stderr.strip()[:200]}\n"
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unavailable: {e}\n"


def file_table(run_dir, exclude=("manifest.json",)):
    """{relative path: {sha256, bytes}} for every file under run_dir."""
    run_dir = Path(run_dir)
    return {str(p.relative_to(run_dir)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in sorted(run_dir.rglob("*")) if p.is_file() and str(p.relative_to(run_dir)) not in exclude}


def check_files(run_dir, table):
    """(missing, changed, extra) against a file table from the manifest."""
    run_dir = Path(run_dir)
    now = file_table(run_dir)
    missing = sorted(k for k in table if k not in now)
    changed = sorted(k for k in table if k in now and now[k]["sha256"] != table[k]["sha256"])
    extra = sorted(k for k in now if k not in table)
    return missing, changed, extra


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
