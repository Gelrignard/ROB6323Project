import csv
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from .process import frame_measurement, main, score_episode, speed_summary


def raw_row(contacts, x=0., y=0., vx=0.):
    return {"com_x_m": str(x), "com_y_m": str(y), "com_z_m": "0.981",
            "com_vx_mps": str(vx), "com_vy_mps": "0", "loaded_contacts_xy_m": json.dumps(contacts)}


class CaptureMarginTests(unittest.TestCase):
    def test_raw_geometry_uses_velocity_and_distances_to_finite_edges(self):
        square = [[1, 1], [0, 1], [0.5, 0.5], [1, 0], [0, 0], [0, 0]]
        result = frame_measurement(raw_row(square, x=0., y=0.5, vx=0.5 / math.sqrt(0.1)))
        self.assertAlmostEqual(result["xcom_x_m"], 0.5)
        self.assertAlmostEqual(result["signed_margin_m"], 0.5)
        for contacts, x, y, margin, vertices in [
            (square, 2., 2., -math.sqrt(2), 4),
            (square, 0., 0.5, 0., 4),
            ([[0, 0], [1, 0], [2, 0]], 3., 1., -math.sqrt(2), 2),
            ([[0, 0], [1, 0]], 0.5, 0., 0., 2),
            ([[0, 0], [0, 0]], 3., 4., -5., 1),
        ]:
            with self.subTest(contacts=contacts, x=x, y=y):
                result = frame_measurement(raw_row(contacts, x=x, y=y))
                self.assertAlmostEqual(result["signed_margin_m"], margin)
                self.assertEqual(result["hull_vertices"], vertices)
        empty = frame_measurement(raw_row([]))
        self.assertEqual(empty["frame_status"], "no_loaded_contact")
        self.assertIsNone(empty["signed_margin_m"])

    def test_missing_input_is_distinct_from_absent_contact(self):
        self.assertEqual(frame_measurement({"x_m": "1"})["frame_status"], "unavailable")
        self.assertEqual(frame_measurement({"signed_margin_m": ""})["frame_status"], "no_loaded_contact")
        with self.assertRaises(ValueError):
            frame_measurement({"signed_margin_m": "inf"})
        with self.assertRaises(ValueError):
            frame_measurement(raw_row([[0, 0, 0]]))

    def test_scores_window_and_reports_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            ep = SimpleNamespace(method="mpc", wind_mps=4., episode="0", folder=Path(directory),
                                 status="passed", elapsed_s=7., reason="")
            missing, _ = score_episode(ep)
            with (ep.folder / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("time_s", "x_m", "signed_margin_m"))
                writer.writerows([(0., 0., 9.), (2., 0., -0.1), (5., 0.1, ""), (7., 0.2, 0.3)])
            summary, frames = score_episode(ep)
            self.assertEqual(len(frames), 3)
            self.assertEqual(summary["valid_frames"], 2)
            self.assertAlmostEqual(summary["mean_margin_m"], 0.1)
            self.assertAlmostEqual(summary["max_margin_m"], 0.3)
            self.assertAlmostEqual(summary["p95_margin_m"], 0.28)
            self.assertEqual(missing["metric_status"], "unavailable")
            ep.status = "failed"
            failed, _ = score_episode(ep)
            self.assertNotIn("mean_margin_m", failed)
            repeat = dict(summary, valid_frames=100, max_margin_m=0.1)
            grouped = speed_summary("mpc", 4., [summary, repeat, missing, failed])
            self.assertEqual(grouped["status"], "mixed")
            self.assertEqual(grouped["passed"], 3)
            self.assertEqual(grouped["unavailable"], 1)
            self.assertEqual(grouped["failed"], 1)
            self.assertAlmostEqual(grouped["max_margin_m"], 0.2)
            self.assertEqual(speed_summary("mpc", 6., [])["status"], "untested")

    def test_partial_windows_are_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            ep = SimpleNamespace(method="ppo", wind_mps=0, episode="1", folder=Path(directory),
                                 status="passed", elapsed_s=10., reason="")
            for times in [(4,), (0, 4, 10), (4, 5, 7), (1.95, 2.05, 6.05)]:
                with self.subTest(times=times):
                    (ep.folder / "frames.csv").write_text(
                        "time_s,signed_margin_m\n" + "".join(f"{t},0.1\n" for t in times), encoding="utf-8")
                    result, frames = score_episode(ep)
                    self.assertTrue(frames)
                    self.assertEqual(result["metric_status"], "unavailable")
                    self.assertIn("timestamps", result["metric_reason"])
                    self.assertNotIn("max_margin_m", result)

    def test_processor_preserves_custom_speed_and_other_trials_on_bad_data(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "recordings"
            out = Path(directory) / "results"
            for method in ("ppo", "sac", "current_mpc", "dial_mpc"):
                folder = data / method
                folder.mkdir(parents=True)
                (folder / "episode.json").write_text(json.dumps({
                    "method": method, "wind_mps": 22, "episode": "1", "status": "passed", "elapsed_s": 10,
                }), encoding="utf-8")
                if method == "ppo":
                    frame = raw_row([[0, 0], [1, 0]], x=0.5, y=0.25)
                elif method == "current_mpc":
                    frame = {"signed_margin_m": "nan"}
                elif method == "dial_mpc":
                    frame = {"x_m": "not numeric", "signed_margin_m": "0.2"}
                else:
                    frame = {"x_m": "0.5"}
                with (folder / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["time_s", *frame])
                    writer.writeheader()
                    # A native clock that brackets both boundaries, landing on neither.
                    writer.writerows({"time_s": n + 0.05, **frame} for n in range(1, 8))
            main(["--data", str(data), "--output", str(out)])
            with (out / "by_speed.csv").open(encoding="utf-8", newline="") as stream:
                rows = {(r["method"], float(r["wind_mps"])): r for r in csv.DictReader(stream)}
            self.assertEqual(float(rows["ppo", 22]["mean_margin_m"]), -0.25)
            self.assertEqual(rows["sac", 22]["status"], "unavailable")
            self.assertEqual(rows["sac", 22]["mean_margin_m"], "")
            self.assertEqual(rows["sac", 3]["status"], "untested")
            for method in ("current_mpc", "dial_mpc"):
                self.assertEqual(rows[method, 22]["status"], "unavailable")
            with (out / "episodes.csv").open(encoding="utf-8", newline="") as stream:
                trials = {r["method"]: r for r in csv.DictReader(stream)}
            self.assertIn("invalid margin input", trials["current_mpc"]["metric_reason"])
            self.assertIn("not numeric", trials["dial_mpc"]["metric_reason"])


if __name__ == "__main__":
    unittest.main()
