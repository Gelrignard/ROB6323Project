"""Exercise the standard 17-candidate steering planner with causal force forecasts."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from mpc.controller import DIALController
from mpc.dial import cost_weights
from mpc.observation import RobotObservation
from sim_env.g1_physics import G1PhysicsEnv


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class ModelOnlyPlant:
    """Allow declared robot model parameters and clocks; reject any plant runtime read."""

    def __init__(self, env):
        self.model = env.model
        self.control_dt = env.control_dt
        self.physics_dt = env.physics_dt
        self.substeps = env.substeps
        self.floor_bounds = env.floor_bounds
        self.requested_floor_bounds = env.requested_floor_bounds

    def __getattr__(self, name):
        raise AssertionError(f"Attempted to read hidden plant data: {name}")


class ForceSteeringTests(unittest.TestCase):
    def setUp(self):
        self.env = G1PhysicsEnv(drag_model="none", floor_bounds=[[0., 0.], [16., 10.]])

    def controller(self, **overrides):
        cfg = json.loads((CONFIGS / "g1_steering_force.json").read_text())
        cfg.update(overrides)
        ctrl = DIALController(ModelOnlyPlant(self.env), cfg)
        self.addCleanup(ctrl.close)
        self.env.reset(qpos=ctrl.initial_qpos, base_xy=ctrl.initial_qpos[:2])
        ctrl.reset(seed=7)
        return ctrl

    def test_preset_preserves_the_original_10m_steering_settings(self):
        expected = json.loads((Path(__file__).parent / "configs" / "g1_steering.json").read_text())
        expected.update(goal_offset=[10., 0.], action_selection="weighted_mean", wind_prediction="feedback_force")
        self.assertEqual(json.loads((CONFIGS / "g1_steering_force.json").read_text()), expected)

    def test_six_costs_per_action_precede_weighting_and_final_plan_is_rescored(self):
        ctrl = self.controller()
        tracking = ctrl._tracking_cost
        real_rollout = ctrl.rollout.rollout
        stages = []
        wind_grids = []
        flags = []

        def observe_rollouts(model, data, initial, inputs, **kwargs):
            # Each group of six must see the same joint targets and six different
            # world-frame pushes, held for the whole trajectory.
            grouped = inputs.reshape(-1, 6, inputs.shape[1], inputs.shape[2])
            goals = grouped[..., :model.nu]
            np.testing.assert_array_equal(goals, np.broadcast_to(goals[:, :1], goals.shape))
            force_index = model.nu + model.body("torso_link").id * 6
            force = grouped[..., force_index:force_index + 2]
            grid = force[0, :, 0].copy()
            np.testing.assert_array_equal(force, np.broadcast_to(grid[None, :, None], force.shape))
            wind_grids.append(grid)
            states, sensors = real_rollout(model, data, initial, inputs, **kwargs)
            ends = states[:, ctrl.substeps - 1::ctrl.substeps]
            upright = 1. - 2. * (ends[..., 5]**2 + ends[..., 6]**2)
            falls = ((ends[..., 3] < .45) | (upright < .5)).any(axis=1)
            lower, upper = ctrl._floor_bounds
            exits = ((ends[..., 1:3] < lower) | (ends[..., 1:3] > upper)).any(axis=(1, 2))
            divergent = (np.diff(states[..., 0], axis=1) <= 0.).any(axis=1)
            flags.append(tuple(f.reshape(-1, 6) for f in (falls, exits, divergent)))
            return states, sensors

        def observe_tracking(candidates, states, sensors):
            costs = tracking(candidates, states, sensors)
            stages.append((candidates.copy(), costs.reshape(len(candidates), 6).copy()))
            return costs

        with patch.object(ctrl, "_tracking_cost", side_effect=observe_tracking), \
                patch.object(ctrl.rollout, "rollout", side_effect=observe_rollouts), \
                patch("mpc.dial.cost_weights", wraps=cost_weights) as weight_call:
            action = ctrl.act(RobotObservation.from_data(self.env.data))

        info, meta = ctrl.last_plan_info, ctrl.metadata()
        self.assertEqual((meta["reference_mode"], meta["action_selection"]), ("goal_steering", "weighted_mean"))
        self.assertEqual([len(actions) for actions, _ in stages], [17, 17, 17, 17, 1])
        self.assertEqual((info["optimization_horizon_rollouts"], info["selected_plan_diagnostic_rollouts"]), (408, 6))
        self.assertEqual(weight_call.call_count, 4)
        np.testing.assert_allclose(wind_grids[-1], ctrl.force_observer.estimate.hypotheses())
        self.assertEqual(np.unique(wind_grids[-1], axis=0).shape, (6, 2))
        for (_, raw), grid, call in zip(stages[:-1], wind_grids, weight_call.call_args_list):
            np.testing.assert_array_equal(grid, wind_grids[-1])
            np.testing.assert_allclose(call.args[0], raw.mean(axis=1), atol=1e-12)

        # Recreate the final softmax independently. Interpolation is linear,
        # so the weighted dense controls must also equal the rescored trajectory.
        candidates, last_costs = stages[-2]
        mean_costs = last_costs.mean(axis=1)
        weights = np.exp(-(mean_costs - mean_costs.min()) / (mean_costs.std() * ctrl.dial_config.temperature))
        weighted = np.einsum("i,ita->ta", weights / weights.sum(), candidates)
        executed_sequence, selected_costs = stages[-1]
        np.testing.assert_allclose(executed_sequence[0], weighted, atol=1e-12)
        target = ctrl._reference_controls[0].copy()
        target[ctrl.active] += ctrl.action_scale * weighted[0]
        np.testing.assert_allclose(action, np.clip(target, *ctrl.model.actuator_ctrlrange.T), atol=1e-12)
        self.assertIsNone(info["selected_candidate_index"])
        self.assertEqual(info["candidate_count"], 17)
        np.testing.assert_allclose(info["selected_costs_by_wind"], selected_costs[0])
        np.testing.assert_array_equal(info["candidate_predicted_fall_counts"], flags[-2][0].sum(axis=1))
        for key, observed in zip(("selected_predicted_falls_by_wind", "selected_predicted_exits_by_wind",
                                  "selected_divergent_by_wind"), flags[-1]):
            np.testing.assert_array_equal(info[key], observed[0])

    def test_hidden_field_and_loads_cannot_change_feedback_at_fixed_observations(self):
        # Keep the 17-candidate weighted controller; a shorter preview suffices
        # here to cover both startup and the first motion-based observer update.
        ctrl = self.controller(horizon_steps=4, knot_intervals=2)
        first = RobotObservation.from_data(self.env.data)
        first_action = ctrl.act(first)
        push = np.zeros((self.env.model.nbody, 3))
        push[self.env.profile.torso_body_id, :2] = [8., -11.]
        self.env.disturbance_callback = lambda _: SimpleNamespace(
            body_forces=push, body_torques=np.zeros_like(push), joint_torques=np.zeros(self.env.model.nv),
            active_event_ids=())
        self.env.step_joint_targets(first_action)
        second = RobotObservation.from_data(self.env.data)
        expected_action = ctrl.act(second)
        expected = ctrl.last_plan_info
        self.assertEqual((expected["optimization_horizon_rollouts"], expected["selected_plan_diagnostic_rollouts"]),
                         (204, 6))
        self.assertEqual(expected["force_observer"]["intervals"], 1)
        # A single observed interval should move the prior in the direction of
        # the push. The five-interval observer is still warming up.
        center = np.asarray(expected["hypothesis_center_xy_N"])
        np.testing.assert_array_equal(np.sign(center), [1., -1.])
        self.assertGreater(np.linalg.norm(center), 1.)
        np.testing.assert_allclose(np.mean(expected["hypothesis_torso_forces_xy_N"], axis=0), center)

        def forbidden(*_):
            raise AssertionError("Attempted to query wind or disturbance field")

        self.env.wind_field = self.env.disturbance_callback = forbidden
        self.env.data.xfrc_applied.fill(1e6)
        self.env.data.qfrc_applied.fill(-1e6)
        self.env.data.qacc_warmstart.fill(np.nan)
        self.env.last_body_wind_forces.fill(np.nan)
        self.env.last_body_wind_torques.fill(np.nan)
        ctrl.reset(seed=7)
        np.testing.assert_array_equal(ctrl.act(first), first_action)
        np.testing.assert_array_equal(ctrl.act(second), expected_action)
        for key in ("force_observer", "hypothesis_torso_forces_xy_N", "selected_costs_by_wind",
                    "selected_predicted_falls_by_wind", "candidate_predicted_fall_counts"):
            self.assertEqual(ctrl.last_plan_info[key], expected[key])
