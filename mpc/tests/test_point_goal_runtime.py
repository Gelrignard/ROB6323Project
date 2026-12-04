"""Archive-independent regression for the first action and physical step of the published pilot."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from mpc.trials import OUTPUT_ROOT, REPO
from mpc.run import run_case


class PointGoalRuntimeTests(unittest.TestCase):
    def test_low_effort_pilot_at_the_normal_physical_entry_point(self):
        # Recorded seed-7, 0.50 m goal, scale-1 vortex. Include the 4 s proposal
        # duration even though this regression executes only the first 20 ms.
        config = json.loads((REPO / "mpc/tests/configs/g1_demo.json").read_text())
        config.update(objective="point_goal_work", work_weight=.01, threads=1)
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=OUTPUT_ROOT) as tmp:
            folder = Path(tmp)
            config_path = folder / "controller.json"
            config_path.write_text(json.dumps(config))
            args = SimpleNamespace(controller_config=config_path, duration=.02, goal_offset=(.5, 0.),
                                   goal_radius=.10, seed=7, output=folder, wind_scale=1.,
                                   surface_patches=4096, disturbance_strength=0., video=False)
            result = run_case(args, "tornado")
            np.testing.assert_allclose(result["goal_xy_m"], [1.47460115585270, 5.00272600007382], atol=1e-10, rtol=0.)
            np.testing.assert_equal(result["floor_bounds_xy_m"], [[0., 0.], [10., 10.]])
            with np.load(folder / "tornado" / "trajectory.npz") as trace:
                np.testing.assert_allclose(trace["time"], [0., .02], atol=1e-12, rtol=0.)
                np.testing.assert_allclose(trace["ctrl"][1, :12], [
                    -.310430520993691, -.121372971477877, -.111240396597028, .686265281615537,
                    -.526806968527635, .011429137583661, -.316701736355076, .029543657722094,
                    .005806585144478, .821078948772348, -.486581981953281, -.019977906104461,
                ], atol=1e-8, rtol=0.)
                np.testing.assert_allclose(trace["qpos"][1, :3], [.975873087680264, 5.002841722928880,
                                                                 .742406806604843], atol=1e-8, rtol=0.)
                np.testing.assert_allclose(trace["wind_force_N"][0], [-1.32631225906560, 25.5467606181303,
                                                                     -.067130737885289], atol=1e-8, rtol=0.)
