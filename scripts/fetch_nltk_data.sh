#!/usr/bin/env bash
# WordNet data for METEOR (similarity group, legacy column) into data/external/nltk_data (git-ignored).
# Compare the printed sha256 with the pinned values in docs/reproducibility.md; metrics_v1 records them per run.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 022  # NLTK refuses a group- or world-writable data dir
mkdir -p data/external/nltk_data
chmod -R go-w data/external  # also when an earlier run created it under a looser umask
NLTK_DATA="$PWD/data/external/nltk_data" uv run python -I -c 'import nltk
for p in ("wordnet", "omw-1.4"):
    assert nltk.download(p, download_dir="data/external/nltk_data", quiet=True, raise_on_error=True), p'
sha256sum data/external/nltk_data/corpora/wordnet.zip data/external/nltk_data/corpora/omw-1.4.zip
