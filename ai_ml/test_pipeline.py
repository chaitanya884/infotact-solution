"""Automated unit and integration tests for the WorldForge AI/ML pipeline."""

import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import action_utils as au
import ai_pipeline_config as apc
import dataset_config as cfg
import frame_preprocessing as fp
import npz_integrator as ni
import synthetic_generator as sg
import validate_dataset as vd
import video_frame_extractor as vfe


class TestWorldForgePipeline(unittest.TestCase):
    def test_existing_dataset_count_and_validation(self):
        paths = cfg.get_episode_paths()
        self.assertEqual(len(paths), 10)
        for p in paths:
            ok, errs = vd.validate_episode(p, expected_frames=10)
            self.assertTrue(ok, f"{p.name} failed: {errs}")

    def test_synthetic_generator_and_action_utils(self):
        frames, actions = sg.generate_synthetic_episode(num_frames=10, episode_number=2, seed=7)
        self.assertEqual(frames.shape, (10, 64, 64, 3))
        self.assertEqual(frames.dtype, np.uint8)
        self.assertEqual(actions.shape, (10,))
        self.assertEqual(actions.dtype, np.int64)
        one_hot = au.one_hot_encode_actions(actions)
        self.assertEqual(one_hot.shape, (10, 5))
        self.assertTrue(np.array_equal(one_hot.argmax(axis=1), actions))

    def test_frame_preprocessing_and_resizing(self):
        raw = np.full((4, 128, 128, 3), 180, dtype=np.uint8)
        resized = fp.to_worldforge_rgb64(raw)
        self.assertEqual(resized.shape, (4, 64, 64, 3))
        self.assertEqual(resized.dtype, np.uint8)
        norm = fp.normalize_frames(resized)
        self.assertEqual(norm.dtype, np.float32)
        self.assertTrue(np.array_equal(fp.denormalize_frames(norm), resized))

    def test_video_extractor_and_npz_integrator(self):
        seq = [np.full((80, 80, 3), i * 10, dtype=np.uint8) for i in range(15)]
        extracted = vfe.extract_frames_from_sequence(seq, target_frames=10)
        actions = np.arange(10, dtype=np.int64) % 5
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "episode_test.npz"
            ni.save_integrated_episode(out_path, extracted, actions)
            ok, errs = vd.validate_episode(out_path, expected_frames=10)
            self.assertTrue(ok, errs)

    def test_ai_pipeline_metadata_validation(self):
        errs = apc.validate_ai_metadata({
            "episode_id": "ep_test",
            "source_type": "ai_generated",
            "prompt": "test prompt",
            "generator": "pending",
            "num_frames": 10,
        })
        self.assertEqual(errs, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
