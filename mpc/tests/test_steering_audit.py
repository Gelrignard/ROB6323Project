import unittest

import mujoco
import numpy as np

from mpc.tests.steering_audit import forecast_errors, predict_motion


class SteeringAuditTests(unittest.TestCase):
    def test_force_and_executed_control_are_aligned_with_the_prediction_interval(self):
        model = mujoco.MjModel.from_xml_string("""
          <mujoco><option timestep="0.002" gravity="0 0 0"/><worldbody>
            <body name="torso_link"><freejoint/><geom type="sphere" size=".09" mass="1"/>
              <body pos="0 0 .2"><joint name="elbow" axis="1 0 0"/>
                <geom type="capsule" fromto="0 0 0 0 0 .2" size=".03" mass=".5"/>
              </body>
            </body>
          </worldbody><actuator><motor joint="elbow"/></actuator></mujoco>""")
        data = mujoco.MjData(model)
        data.time = 0.7
        targets = (0.5 * np.cos(np.arange(24) * 0.5))[:, None]
        targets[0] = 10.0  # State-zero ctrl is never applied in this recording.
        force_xy = np.array([0.2, 2.0])
        times, positions, velocities = [data.time], [data.qpos.copy()], [data.qvel.copy()]
        for target in targets[1:]:
            data.ctrl[:] = target
            data.xfrc_applied[model.body("torso_link").id, :2] = force_xy
            mujoco.mj_step(model, data, nstep=10)
            times.append(data.time)
            positions.append(data.qpos.copy())
            velocities.append(data.qvel.copy())
        rows = predict_motion(
            model,
            np.array(times),
            np.array(positions),
            np.array(velocities),
            targets,
            np.tile(force_xy, (len(times), 1)),
            0.02,
            0.002,
        )
        scores = forecast_errors(rows)
        self.assertEqual(scores["0.02s"]["starts"], 5)
        self.assertEqual(scores["0.4s"]["starts"], 1)
        for score in scores.values():
            self.assertLess(score["inferred_vy_mps_rmse"], 1e-9)
            self.assertLess(score["inferred_tilt_deg_rmse"], 1e-8)
            self.assertGreater(score["zero_vy_mps_rmse"], 0.001)
