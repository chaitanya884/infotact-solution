# WorldForge AI/ML Pipeline Guide

## Modules (`ai_ml/`)
- `dataset_config.py`: Shared dataset paths and schema constants (`64x64x3` `uint8` RGB frames, `int64` actions).
- `validate_dataset.py`: Validates `.npz` episode files against schema and action ID constraints.
- `synthetic_generator.py`: Generates parameterized synthetic episodes with overwrite protection.
- `action_utils.py`: Validates `int64` action arrays, performs one-hot encoding, and maps provisional labels.
- `frame_preprocessing.py`: Normalizes/denormalizes RGB frames and resizes arbitrary RGB frames to `64x64x3` `uint8`.
- `ai_pipeline_config.py`: Defines staging paths and metadata validation for AI-generated episodes.
- `video_frame_extractor.py`: Samples target frames from frame sequences or video files (`cv2` optional) and resizes to `64x64x3`.
- `npz_integrator.py`: Combines standardized frames and actions into compressed `.npz` files with backup-before-overwrite.
- `test_pipeline.py`: Automated unit and integration tests for all pipeline modules.

## Running Tests
```bash
python ai_ml/validate_dataset.py
python ai_ml/test_pipeline.py
```
