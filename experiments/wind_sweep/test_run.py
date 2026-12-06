import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.wind_sweep import run


class WindSweepRunnerTests(unittest.TestCase):
    def test_initial_loading_does_not_count_as_landing(self):
        for history, expected in (([], 0), ([0, 0, 0], 0), ([0, 1, 1], 0),
                                  ([1, 0, 0, 1], 1), ([0, 1, 0, 1, 0, 1], 2)):
            with self.subTest(history=history):
                frames = [{"foot": loaded} for loaded in history]
                self.assertEqual(run.landing_count(frames, "foot"), expected)

    def test_record_commit_resume_and_changed_preset(self):
        settings = {"controller_config": {"speed": 0.18}}
        episode = dict(method="dial_mpc", wind_mps=3, episode="7", elapsed_s=0., status="error",
                       reason="simulation error", metadata={"settings": settings})
        frame = dict(time_s=0., x_m=1., y_m=5., signed_margin_m=None, loaded_contacts_xy_m="[]")
        with TemporaryDirectory() as tmp, patch.object(run, "simulate", return_value=([frame], episode)) as sim:
            args = (Path(tmp), "dial_mpc", 3, 7)
            run.run_one(*args, settings, "preset.json")
            case = Path(tmp) / "dial_mpc/wind_3/seed_7"
            self.assertEqual(json.loads((case / "episode.json").read_text()), episode)
            with (case / "frames.csv").open(newline="") as source:
                row = next(csv.DictReader(source))
            self.assertEqual(row["signed_margin_m"], "")
            self.assertEqual(run.run_one(*args, settings, "preset.json"), episode)
            with self.assertRaises(FileExistsError):
                run.run_one(*args, {"controller_config": {"speed": 0.4}}, "preset.json")
            sim.assert_called_once()

    def test_interrupted_trial_can_restart(self):
        with TemporaryDirectory() as tmp, patch.object(run, "simulate", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                run.run_one(Path(tmp), "dial_mpc", 3, 7, {}, "preset.json")
            self.assertEqual(list(Path(tmp).rglob("episode.json")), [])
            self.assertFalse((Path(tmp) / "dial_mpc/wind_3/seed_7").exists())
