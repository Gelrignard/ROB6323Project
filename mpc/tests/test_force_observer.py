import unittest
from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np

from mpc.controller import DIALController
from mpc.force_observer import ForceObserver
from mpc.observation import RobotObservation
from sim_env.g1_physics import G1PhysicsEnv


class ForceObserverTests(unittest.TestCase):
    def setUp(self):
        self.env = G1PhysicsEnv(drag_model="none")
        self.observer = ForceObserver(self.env.model)
        self.addCleanup(self.observer.close)

    def step_with_force(self, force, target=None):
        model, data = self.env.model, self.env.data
        target = self.env.profile.home_ctrl if target is None else target
        previous = RobotObservation.from_data(data)
        data.ctrl[:] = np.clip(target, *model.actuator_ctrlrange.T)
        data.xfrc_applied[model.body("torso_link").id, :2] = force
        for _ in range(self.env.substeps):
            mujoco.mj_step(model, data)
        return previous, target, RobotObservation.from_data(data)

    def test_recovers_known_push_through_ground_contacts_and_reversal(self):
        obs = self.observer
        for _ in range(7):
            calm = obs.update(*self.step_with_force([0., 0.]))
        self.assertGreater(self.env.data.ncon, 0)
        np.testing.assert_allclose(calm.center_N, 0., atol=1e-5)
        self.assertLess(calm.radius_N, obs.max_radius_N)
        for _ in range(10):
            pushed = obs.update(*self.step_with_force([8., -11.]))
        np.testing.assert_allclose(pushed.center_N, [8., -11.], atol=.5)
        self.assertEqual(pushed.intervals, 5)
        reversed_once = obs.update(*self.step_with_force([-6., 12.]))
        self.assertGreater(reversed_once.weighted_velocity_rms, pushed.weighted_velocity_rms)
        self.assertGreater(reversed_once.radius_N, pushed.radius_N)
        for _ in range(5):
            reversal = obs.update(*self.step_with_force([-6., 12.]))
        np.testing.assert_allclose(reversal.center_N, [-6., 12.], atol=.5)

    def test_hypotheses_span_both_axes_and_recenter_without_changing_radius(self):
        for _ in range(5):
            estimate = self.observer.update(*self.step_with_force([8., -11.]))
        centered, zero = estimate.hypotheses(), estimate.hypotheses(zero_center=True)
        np.testing.assert_allclose(centered.mean(axis=0), estimate.center_N, atol=1e-12)
        np.testing.assert_allclose(zero.mean(axis=0), [0., 0.], atol=1e-12)
        np.testing.assert_allclose(centered - estimate.center_N, zero, atol=1e-12)
        np.testing.assert_allclose(zero[3:], -zero[:3])
        np.testing.assert_allclose(np.linalg.norm(zero, axis=1), estimate.radius_N)
        self.assertTrue(np.all(zero.min(axis=0) <= -.86 * estimate.radius_N))
        self.assertTrue(np.all(zero.max(axis=0) >= .86 * estimate.radius_N))
        self.observer.reset()
        startup = self.observer.estimate
        self.assertEqual(startup.intervals, 0)
        self.assertEqual(startup.radius_N, self.observer.max_radius_N)
        np.testing.assert_array_equal(startup.center_N, [0., 0.])

    def test_uses_clipped_previous_command_and_checks_interval(self):
        obs = self.observer
        command = self.env.profile.home_ctrl.copy()
        command[0] = self.env.model.actuator_ctrlrange[0, 1] + 1.
        previous, _, current = self.step_with_force([0., 0.], command)
        clipped = np.clip(command, *self.env.model.actuator_ctrlrange.T)
        requested = obs.update(previous, command, current)
        obs.reset()
        applied = obs.update(previous, clipped, current)
        np.testing.assert_array_equal(requested.center_N, applied.center_N)
        np.testing.assert_allclose(requested.center_N, 0., atol=1e-5)
        with self.assertRaisesRegex(ValueError, "one complete control interval"):
            obs.update(current, clipped, current)

    def test_upper_force_forecast_follows_observed_direction_and_preserves_other_five(self):
        initial = self.observer.estimate
        for center in (np.array([4., 9.]), np.array([-6., -3.])):
            estimate = replace(initial, center_N=center, radius_N=1.75)
            regular = estimate.hypotheses(upper_gain=1.)
            forecasts = estimate.hypotheses(upper_gain=1.8)
            extended = int(np.argmax((regular - center) @ center))
            mask = np.arange(6) != extended
            self.assertEqual(forecasts.shape, (6, 2))
            np.testing.assert_array_equal(forecasts[mask], regular[mask])
            expected = center * (1.8 + estimate.radius_N / np.linalg.norm(center))
            np.testing.assert_allclose(forecasts[extended], expected, atol=1e-12)
            np.testing.assert_array_equal(estimate.hypotheses(zero_center=True, upper_gain=1.8),
                                          estimate.hypotheses(zero_center=True))
        np.testing.assert_array_equal(initial.hypotheses(upper_gain=2.), initial.hypotheses())
        for gain in (.9, np.nan, np.inf):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                initial.hypotheses(upper_gain=gain)

    def test_unobservable_axis_broadens_ring_and_large_estimate_is_bounded(self):
        observer = self.observer
        observer.history.append((np.diag([3., 0.]), np.array([300., 0.])))
        fit = observer._fit()
        self.assertEqual(fit.radius_N, observer.max_radius_N)
        self.assertEqual(fit.weakest_sensitivity_per_N, 0.)
        self.assertGreater(np.linalg.norm(fit.unconstrained_N), observer.center_limit_N)
        np.testing.assert_allclose(fit.center_N, [observer.center_limit_N, 0.], atol=1e-5)

    def test_observer_information_bounds_and_command_handoff(self):
        def forbidden(*_):
            raise AssertionError("planner accessed plant wind data")

        runs = []
        for mode in ("feedback_force", "zero_center_force"):
            self.env.reset()
            cfg = dict(wind_prediction=mode, action_selection="best_sample", goal_offset=[10., 0.],
                       samples=2, horizon_steps=4, knot_intervals=2, iterations=1, init_iterations=1, threads=1)
            controller = DIALController(self.env, cfg)
            self.addCleanup(controller.close)
            controller.reset(seed=5)
            first = RobotObservation.from_data(self.env.data)
            with patch.object(self.env, "wind_field", forbidden), patch.object(self.env, "disturbance_callback", forbidden):
                action = controller.act(first)
                self.assertEqual(controller.last_plan_info["force_observer"]["intervals"], 0)
                _, _, current = self.step_with_force([6., -8.], action)
                with patch.object(controller.force_observer, "update", wraps=controller.force_observer.update) as update:
                    controller.act(current)
                previous, last_target, _ = update.call_args.args
                self.assertEqual(previous.time, first.time)
                np.testing.assert_array_equal(last_target, action)
                info = controller.last_plan_info
                self.assertEqual(info["force_observer"]["intervals"], 1)
                self.assertNotIn("wind_hypotheses_xy_mps", info)
                self.assertEqual(info["wind_hypothesis_count"], 6)
                self.assertEqual(info["sampling_seed"], 5)
                self.assertEqual(controller.metadata()["external_load_access"], "none")
                runs.append((action, info))
                controller.reset(seed=5)
                controller.act(first)
                self.assertEqual(controller.last_plan_info["force_observer"]["intervals"], 0)
        (action, feedback), (control_action, control) = runs
        np.testing.assert_allclose(action, control_action)
        self.assertEqual(feedback["force_observer"], control["force_observer"])
        np.testing.assert_allclose(feedback["hypothesis_center_xy_N"], [6., -8.], atol=1.)
        self.assertEqual(control["hypothesis_center_xy_N"], [0., 0.])
        np.testing.assert_allclose(np.asarray(feedback["hypothesis_torso_forces_xy_N"]) - feedback["hypothesis_center_xy_N"],
                                   control["hypothesis_torso_forces_xy_N"], atol=1e-10)
