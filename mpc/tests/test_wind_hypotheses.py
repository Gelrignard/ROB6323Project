"""Contracts for paired hypothetical wind rollouts and their physical diagnostics."""

import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from mpc.controller import DIALController
from mpc.observation import RobotObservation
from mpc.wind_hypotheses import pelvis_terminations, sample_hypotheses
from sim_env.g1_physics import G1PhysicsEnv


class WindHypothesisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = G1PhysicsEnv(drag_model="none")

    def controller(self, mode="six_hypotheses", selection="best_sample"):
        controller = DIALController(self.env, dict(
            goal_offset=[10., 0.], samples=3, horizon_steps=4, knot_intervals=2,
            iterations=1, init_iterations=2, threads=1, wind_prediction=mode, action_selection=selection))
        self.addCleanup(controller.close)
        controller.reset(seed=7)
        return controller

    def test_pairs_and_costs_are_shared_through_refinements(self):
        ctrl = self.controller()
        observation = RobotObservation.from_data(self.env.data)
        observed_winds, batches, wind_costs = [], [], []
        cost, rollout = ctrl._rollout_cost, ctrl.rollout.rollout

        def capture_cost(candidates):
            scores = cost(candidates)
            individual = ctrl._wind_outcomes[0].copy()
            np.testing.assert_allclose(scores, individual.mean(axis=1))
            wind_costs.append(individual)
            observed_winds.append(ctrl._winds.copy())
            return scores

        def capture_rollouts(model, data, initial, controls, **kwargs):
            batched_states, sensors = rollout(model, data, initial, controls, **kwargs)
            batches.append((controls.copy(), batched_states))
            return batched_states, sensors

        with patch.object(ctrl, "_rollout_cost", side_effect=capture_cost), \
                patch.object(ctrl.rollout, "rollout", side_effect=capture_rollouts):
            action = ctrl.act(observation)
        self.assertEqual(len(batches), 2)
        np.testing.assert_array_equal(observed_winds[0], observed_winds[1])
        wind = observed_winds[-1]
        np.testing.assert_allclose(wind[::2], -wind[1::2])
        np.testing.assert_allclose(np.linalg.norm(wind, axis=1), [2, 2, 6, 6, 10, 10])

        info = ctrl.last_plan_info
        candidate = info["selected_candidate_index"]
        self.assertEqual((info["candidate_count"], info["wind_hypothesis_count"]), (4, 6))
        np.testing.assert_allclose(info["selected_costs_by_wind"], wind_costs[-1][candidate])
        self.assertAlmostEqual(wind_costs[-1][candidate].mean(), wind_costs[-1].mean(axis=1).min())
        self.assertEqual(info["candidate_predicted_fall_counts"][candidate], sum(info["selected_predicted_falls_by_wind"]))
        model = ctrl.model
        inputs, states = batches[-1]
        ticks = 4 * ctrl.substeps
        inputs = inputs.reshape(4, 6, ticks, -1)
        applied = inputs[..., model.nu:].reshape(4, 6, ticks, model.nbody, 6)
        expected = np.zeros((6, model.nbody, 6))
        expected[:, model.body("torso_link").id, :2] = info["hypothesis_torso_forces_xy_N"]
        np.testing.assert_array_equal(applied, np.broadcast_to(expected[None, :, None], applied.shape))
        controls = inputs[..., :model.nu]
        np.testing.assert_array_equal(controls, np.broadcast_to(controls[:, :1], controls.shape))
        np.testing.assert_allclose(controls[candidate, 0, 0], action)

        # Verify one packed (candidate, wind) against direct MuJoCo stepping.
        scenario = 3
        physical = mujoco.MjData(model)
        mujoco.mj_setState(model, physical, ctrl._initial_state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        physical.xfrc_applied[:] = expected[scenario]
        for joint_targets in controls[candidate, scenario]:
            physical.ctrl[:] = joint_targets
            mujoco.mj_step(model, physical)
        predicted = states[candidate * 6 + scenario, -1]
        np.testing.assert_allclose(predicted[1:1 + model.nq], physical.qpos, atol=1e-9)
        np.testing.assert_allclose(predicted[1 + model.nq:], physical.qvel, atol=1e-9)
        self.assertGreater(np.ptp(info["selected_costs_by_wind"]), 0.)

    def test_poisoned_plant_cannot_change_hypotheses_or_actions(self):
        ctrl = self.controller()
        obs = RobotObservation.from_data(self.env.data)
        first = ctrl.act(obs)
        first_wind = ctrl.last_plan_info["wind_hypotheses_xy_mps"]
        ctrl.act(obs)
        self.assertFalse(np.array_equal(first_wind, ctrl.last_plan_info["wind_hypotheses_xy_mps"]))
        def oracle(*_):
            raise AssertionError("Controller requested a hidden wind observation")
        with patch.object(self.env, "wind_field", oracle), patch.object(self.env, "disturbance_callback", oracle):
            ctrl.reset(seed=7)
            self.env.data.xfrc_applied.fill(3e5)
            self.env.data.qacc_warmstart.fill(np.nan)
            try:
                np.testing.assert_array_equal(ctrl.act(obs), first)
            finally:
                self.env.data.xfrc_applied.fill(0.)
                self.env.data.qacc_warmstart.fill(0.)
            self.assertEqual(ctrl.last_plan_info["wind_hypotheses_xy_mps"], first_wind)
            self.assertEqual(ctrl.metadata()["external_load_access"], "none")
        # Only the separate hypothesis generator consumes these uniform draws.
        rng = np.random.default_rng(np.random.SeedSequence(7, spawn_key=(1,)))
        np.testing.assert_array_equal(sample_hypotheses(rng, np.array([2., 6., 10.])), first_wind)

    def test_terminal_fall_and_arena_exit_are_separate(self):
        states = np.zeros((4, 5, 8))
        states[..., 3:5] = [1., 1.]  # pelvis z and quaternion w
        states[1, -1, 3] = .44
        states[2, -1, 4:6] = np.sqrt(.5)
        states[3, -1, 1] = 2.
        falls, exits = pelvis_terminations(states, [[-1., -1.], [1., 1.]])
        np.testing.assert_array_equal(falls, [False, True, True, False])
        np.testing.assert_array_equal(exits, [False, False, False, True])

    def test_single_no_load_and_weighted_actions_get_matching_forecasts(self):
        obs = RobotObservation.from_data(self.env.data)
        for mode, selection, futures in [("none", "best_sample", 1), ("six_hypotheses", "weighted_mean", 6)]:
            with self.subTest(mode=mode, selection=selection):
                ctrl = self.controller(mode, selection)
                ctrl.act(obs)
                info = ctrl.last_plan_info
                self.assertEqual(info["candidate_count"], 4)
                self.assertEqual(len(info["selected_predicted_falls_by_wind"]), futures)
                self.assertEqual(info["selected_candidate_index"] is None, selection == "weighted_mean")
                if mode == "none":
                    self.assertEqual(info["hypothesis_torso_forces_xy_N"], [[0., 0.]])
