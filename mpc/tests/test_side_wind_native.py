"""Verify the applied physical crosswind independently of the walking optimizer."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mpc.run import run_case
from mpc.tests.test_run import CaseDiagnosticController


class SideWindPhysicsTests(unittest.TestCase):
    def test_prescribed_side_speed_drives_surface_drag_in_world_y(self):
        initial_forces = []
        with tempfile.TemporaryDirectory() as tmp:
            for speed in (2., 4.):
                folder = Path(tmp) / str(speed)
                args = SimpleNamespace(
                    controller_config=None, duration=.02, seed=7, goal_offset=[10., 0.],
                    side_wind_mps=speed, wind_scale=.25, surface_patches=128,
                    disturbance_strength=1., output=folder, video=False,
                )
                with patch("mpc.controller.DIALController", side_effect=CaseDiagnosticController):
                    summary = run_case(args, "side_wind")
                self.assertEqual(summary["drag_model"], "surface")
                self.assertEqual(summary["wind_scale"], 1.)
                self.assertEqual(summary["wind_field"]["kind"], "uniform")
                np.testing.assert_array_equal(summary["wind_field"]["velocity_mps"], [0., speed, 0.])
                self.assertFalse(summary["disturbances"]["config"]["enabled"])
                with np.load(folder / "side_wind" / "trajectory.npz") as states:
                    initial_forces.append(states["wind_force_N"][0].copy())
                    np.testing.assert_array_equal(states["disturbance_body_forces_N"], 0.)
                    np.testing.assert_array_equal(states["disturbance_body_torques_Nm"], 0.)
                    np.testing.assert_array_equal(states["disturbance_joint_torques_Nm"], 0.)

        # Both robots start at rest in the same pose. Doubling ambient speed
        # quadruples panel pressure before body motion affects relative flow.
        self.assertGreater(initial_forces[0][1], 0.)
        np.testing.assert_allclose(initial_forces[1], 4. * initial_forces[0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
