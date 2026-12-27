# WorldForge AI/ML Dataset Documentation

## 1. Overview
The WorldForge dataset contains synthetic environment episodes for developing an action-conditioned generative world model.

## 2. Dataset Structure
Each episode is stored separately in NPZ format.

- episode_001.npz
- episode_002.npz
- episode_003.npz
- Up to episode_010.npz

## 3. Frame Specifications
- Image height: 64 pixels
- Image width: 64 pixels
- Channels: 3 (RGB)
- Data type: uint8
- Frames per episode: 10

## 4. Action Data
Actions are stored as NumPy integer arrays.

Current action values are provisional and require confirmation from the team.

## 5. Storage Format
Each NPZ file contains:
- frames
- actions

## 6. Future Improvements
- Increase episode length.
- Improve action diversity.
- Implement pretrained VAE encoding.
- Prepare data for Diffusion Transformer training.

## 7. Project Goal
Prepare structured video and action data for predicting future environment frames based on previous frames and user actions.

## Configuration
Shared paths and schema constants are defined in `ai_ml/dataset_config.py`.
