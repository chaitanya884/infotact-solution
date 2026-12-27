# WorldForge AI/ML

WorldForge AI/ML dataset, validation, preprocessing, and episode integration pipeline.

## Dataset Format
Each episode is stored as a compressed `.npz` archive in `ai_ml/dataset/`:
- `frames`: `(T, 64, 64, 3)` `uint8` RGB array
- `actions`: `(T,)` `int64` array with provisional action IDs `{0, 1, 2, 3, 4}`

Currently `ai_ml/dataset/` contains 10 validated synthetic episodes (`episode_001.npz` to `episode_010.npz`).
The video extraction and NPZ integration modules are ready for real AI-generated video inputs when provided.

## Setup & Verification
```bash
pip install -r ai_ml/requirements.txt
python ai_ml/validate_dataset.py
python ai_ml/test_pipeline.py
```

See [ai_ml/PIPELINE.md](ai_ml/PIPELINE.md) for module-by-module documentation.
