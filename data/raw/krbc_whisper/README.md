# Whisper transcripts (group-4 reference)

The group-4 similarity reference is the team's Whisper transcripts of the KRBC International broadcast audio
(openai/whisper-large-v3-turbo, one JSON per video). They are team data and are not part of this repository.

To score group 4, extract the team's Whisper share into this folder so that the transcripts land at
`out/<day folder>/R<nn>_<video_id>.json`, for example `out/otherday26/R01_8gj1svKdNMI.json`. Take only its `out/`
folder, so this `README.md` stays as it is:

```
unzip <team share>.zip 'out/*' -d data/raw/krbc_whisper
```

`SHA256SUMS` lists the 31 transcripts the scorer reads (the eval races of 11-01, 11-07 and 11-14); every one it uses
must match. Other files in `out/` are ignored, and `.gitignore` keeps all of them out of commits.

Without the transcripts, `src/scoring/metrics_v1.py` refuses to score group 4; run it with `--no-text` (groups 1 to 3
and CIU only). Details: `docs/data.md` section 5, `docs/metrics.md` group 4.
