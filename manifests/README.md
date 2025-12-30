# Manifests

This folder stores *small, version-controlled tables* that describe exactly what data the project uses.

Expected files (created by scripts later):

- `event_manifest.csv` — real GWTC events with GPS time, run, detector availability, and labels (`BBH` vs `NS-present`).
- `synthetic_manifest.csv` — synthetic injections (PyCBC) with waveform parameters and labels.
- `splits.json` — train/val/test splits (train on O1–O3, test on O4a).
- Logs like `download_log.csv`, `spectrogram_log.csv`.

Why manifests matter:

- They are the reproducibility backbone (see ADR-009).
- They let the pipeline be rerun without guessing what data was used.
