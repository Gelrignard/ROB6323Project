"""Physical recording and failure reporting; no assertion of walking skill."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from mpc.run import _goal_floor_bounds, _record_goal, main, run_case, run_episode
from sim_env.g1_physics import G1PhysicsEnv


class DiagnosticController:
    name = "standing diagnostic for recorder test"
    command_speed = .2
    last_plan_info = {}

    def __init__(self, env):
        self.env = env

    def act(self, observation):
        return self.env.profile.home_ctrl.copy()


class CaseDiagnosticController(DiagnosticController):
    """Exercise scenario routing without constructing the walking optimizer."""

    def __init__(self, env, config):
        super().__init__(env)
        self.initial_qpos = env.profile.home_qpos.copy()
        self.initial_qpos[:2] = [1., 5.]
        self.closed = False

    def reset(self, seed):
        self.seed = seed

    def act(self, observation):
        targets = super().act(observation)
        targets[self.env.model.actuator("left_elbow_joint").id] += .05
        return targets

    def close(self):
        self.closed = True


class RecorderTests(unittest.TestCase):
    def test_cli_defaults_to_the_force_steering_walk_and_accepts_a_short_baseline(self):
        package = Path(__file__).resolve().parents[1]
        goal_hit = {"first_upright_goal_entry_s": 50., "failure_reason": None}
        with patch("mpc.run.run_case", return_value=goal_hit) as run:
            self.assertEqual(main([]), 0)
        run.assert_called_once()
        args, scenario = run.call_args.args
        self.assertEqual((scenario, args.wind_scale, args.duration, args.seed), ("tornado", .25, 65., 7))
        self.assertEqual(args.output, package.parent / "outputs" / "dial_mpc" / "force_steering")
        self.assertEqual(args.controller_config, package / "configs" / "g1_steering_force.json")
        config = json.loads(args.controller_config.read_text())
        self.assertEqual((config["wind_prediction"], config["goal_offset"]), ("feedback_force", [10., 0.]))

        baseline = package / "tests" / "configs" / "g1_demo.json"
        with patch("mpc.run.run_case", return_value={"completed_requested_duration": True}) as run:
            self.assertEqual(main(["--cases", "calm", "--duration", "4", "--controller-config", str(baseline)]), 0)
        run.assert_called_once()
        args, scenario = run.call_args.args
        self.assertEqual((scenario, args.duration, args.controller_config), ("calm", 4., baseline))
        self.assertIsNone(args.goal_offset)
        self.assertNotIn("goal_offset", json.loads(baseline.read_text()))

    def test_cli_goal_exit_status_requires_upright_entry_and_no_controller_error(self):
        cases = ((None, None, True, 1), (0., None, True, 0),
                 (.02, 'pelvis_height_or_tilt_limit', False, 0),
                 (.02, 'integration_or_controller_error: invalid action', False, 1))
        for hit, failure, completed, expected in cases:
            result = dict(first_upright_goal_entry_s=hit, failure_reason=failure,
                          completed_requested_duration=completed)
            with self.subTest(result=result), patch('mpc.run.run_case', return_value=result):
                self.assertEqual(main(['--cases', 'calm', '--goal-offset', '1', '0']), expected)
        with patch('mpc.run.run_case', return_value={'completed_requested_duration': True}):
            self.assertEqual(main(['--cases', 'calm']), 0)

    def test_goal_config_override_resizes_physical_floor_and_records_heading(self):
        controllers = []

        def diagnostic(env, config):
            self.assertEqual(config['goal_offset'], [10., 0.])
            controller = CaseDiagnosticController(env, config)
            controller.last_plan_info = {'desired_heading_rad': .2}
            controllers.append(controller)
            return controller

        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / 'settings.json'
            config.write_text(json.dumps({'goal_offset': [-3, 2], 'goal_radius': .12}))
            args = SimpleNamespace(controller_config=config, duration=.02, seed=7, goal_offset=[10., 0.],
                                   wind_scale=1., surface_patches=128, disturbance_strength=0.,
                                   output=folder, video=False)
            with patch('mpc.controller.DIALController', side_effect=diagnostic):
                result = run_case(args, 'calm')
            self.assertEqual(result['goal_radius_m'], .12)
            np.testing.assert_allclose(result['goal_xy_m'], result['initial_xy_m'] + [10., 0.])
            np.testing.assert_allclose(result['floor_bounds_xy_m'], [[0, 0], [16, 10]])
            self.assertFalse(result['goal_success'])
            self.assertIsNone(result['first_upright_goal_entry_s'])
            env = controllers[0].env
            np.testing.assert_allclose(env.model.geom('test_floor').size[:2], [8, 5])
            env.data.qpos[:2] = [14, 5]
            mujoco.mj_forward(env.model, env.data)
            self.assertIsNone(env.failure_reason())
            with patch('sim_env.g1_physics.load_g1_model', return_value=env.model):
                supplied = G1PhysicsEnv(drag_model='none')
            np.testing.assert_array_equal(supplied.floor_bounds, env.floor_bounds)
            self.assertIsNone(supplied.requested_floor_bounds)
            with np.load(Path(folder) / 'calm' / 'trajectory.npz') as trace:
                np.testing.assert_array_equal(trace['pelvis_xy_m'], trace['qpos'][:, :2])
                np.testing.assert_allclose(trace['desired_heading_time_s'], [0.])
                np.testing.assert_allclose(trace['desired_heading_rad'], [.2])
                np.testing.assert_allclose(trace['goal_distance_m'][-1], result['terminal_goal_distance_m'])

    def test_lateral_goal_scores_first_upright_entry_and_preserves_a_later_exit(self):
        states = np.zeros((4, 7))
        states[:, :3] = [[2, 4, .75], [2, 5, .30], [2, 5.04, .75], [2.2, 5.3, .75]]
        states[:, 3] = states[:, 6] = np.sqrt(.5)  # yaw +90 degrees
        trace = {'qpos': states, 'time': np.array([0., .02, .04, .06]), 'upright': np.ones(4)}
        result = _record_goal(trace, [], np.array([0., 1.]), .1, np.array([[0, 0], [10, 10]]))
        self.assertTrue(result['goal_success'])
        self.assertAlmostEqual(result['first_upright_goal_entry_s'], .04)
        self.assertEqual(result['minimum_goal_distance_m'], 0.)
        self.assertAlmostEqual(result['minimum_upright_goal_distance_m'], .04)
        self.assertAlmostEqual(result['terminal_goal_distance_m'], np.hypot(.2, .3))
        self.assertAlmostEqual(result['cross_track_displacement_m'], -.2)
        self.assertAlmostEqual(result['along_goal_direction_m'], 1.3)
        self.assertAlmostEqual(result['terminal_pelvis_heading_rad'], np.pi / 2)
        np.testing.assert_array_equal(_goal_floor_bounds(np.array([-6., -7.]), .1), [[-10., -7.], [10., 10.]])

    def test_calm_case_disables_air_and_injected_loads_even_during_joint_motion(self):
        controllers = []
        def diagnostic(env, config):
            controllers.append(CaseDiagnosticController(env, config))
            return controllers[-1]

        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(controller_config=None, duration=.06, seed=7,
                                   wind_scale=3., surface_patches=128,
                                   disturbance_strength=1., output=folder, video=False)
            with patch("mpc.controller.DIALController", side_effect=diagnostic), \
                 patch("mpc.run.make_wind_field", side_effect=AssertionError("Calm must not construct a field")), \
                 patch("sim_env.surface_drag.SurfaceDrag", side_effect=AssertionError("Calm must not construct surface drag")):
                summary = run_case(args, "calm")
            controller = controllers[0]
            env = controller.env
            self.assertTrue(controller.closed)
            self.assertEqual(env.drag_model, "none")
            self.assertEqual(env.wind_scale, 0.)
            self.assertIsNone(env.wind_field)
            self.assertIsNone(env.surface_drag)
            self.assertIsNone(env.disturbance_callback)
            self.assertEqual(env.model.opt.density, 0.)
            self.assertEqual(env.model.opt.viscosity, 0.)
            np.testing.assert_array_equal(env.model.opt.wind, np.zeros(3))
            self.assertTrue(summary["completed_requested_duration"])
            self.assertIsNone(summary["wind_field"])
            self.assertIsNone(summary["surface_model"])
            self.assertFalse(summary["disturbances"]["config"]["enabled"])
            self.assertEqual(summary["disturbances"]["events"], [])
            with np.load(Path(folder) / "calm" / "trajectory.npz") as states:
                self.assertGreater(np.max(np.abs(states["qvel"][:, 6:])), 1e-3)
                for key in ("wind_force_N", "wind_torque_about_com_Nm", "wind_body_forces_N",
                            "wind_body_torques_Nm", "disturbance_body_forces_N",
                            "disturbance_body_torques_Nm", "disturbance_joint_torques_Nm"):
                    with self.subTest(load=key):
                        self.assertEqual(len(states[key]), 30)
                        np.testing.assert_array_equal(states[key], np.zeros_like(states[key]))

    def test_random_and_tornado_cases_retain_surface_load_routing(self):
        for scenario, field_kind, wind_scale in (("random", "calm", 1.), ("tornado", "tornado", 2.4)):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as folder:
                args = SimpleNamespace(controller_config=None, duration=4., seed=7,
                                       wind_scale=2.4, surface_patches=128,
                                       disturbance_strength=1., output=folder, video=False)
                def inspect_routing(env, controller, **kwargs):
                    self.assertEqual(env.drag_model, "surface")
                    self.assertIsNotNone(env.surface_drag)
                    self.assertEqual(env.wind_field.config.kind, field_kind)
                    self.assertEqual(env.wind_scale, wind_scale)
                    self.assertEqual(kwargs["wind_metadata"]["kind"], field_kind)
                    disturbances = kwargs["disturbance_metadata"]
                    self.assertEqual(disturbances["config"]["enabled"], scenario == "random")
                    self.assertEqual(bool(disturbances["events"]), scenario == "random")
                    if scenario == "random":
                        event = disturbances["events"][0]
                        sample = env.disturbance_callback(event["start_s"] + event["duration_s"] / 2)
                        self.assertGreater(np.linalg.norm(sample.body_forces), 0.)
                    return {"scenario": scenario, "elapsed_simulation_s": 0., "forward_progress_m": 0.,
                            "walking_success": False, "failure_reason": None, "wall_seconds": 0.}
                with patch("mpc.controller.DIALController", side_effect=CaseDiagnosticController), \
                     patch("mpc.run.run_episode", side_effect=inspect_routing) as episode:
                    run_case(args, scenario)
                episode.assert_called_once()

    def test_records_distinct_control_and_load_clocks_and_never_calls_standing_walking(self):
        env = G1PhysicsEnv(drag_model="none", record_wind_history=True)
        initial = env.data.qpos.copy()
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "run"
            summary = run_episode(env, DiagnosticController(env), duration=.06,
                                  output=destination, scenario="calm", seed=7)
            self.assertTrue(summary["completed_requested_duration"])
            self.assertFalse(summary["walking_success"])
            self.assertEqual(summary["controller"], DiagnosticController.name)
            np.testing.assert_array_equal(initial, summary["initial_qpos"])
            with np.load(destination / "trajectory.npz") as states:
                np.testing.assert_allclose(states["time"], [0., .02, .04, .06])
                self.assertEqual(states["qpos"].shape, (4, env.model.nq))
                self.assertEqual(states["foot_contact"].shape, (4, 2))
                np.testing.assert_allclose(states["wind_sample_time_s"], np.arange(30) * .002)
                np.testing.assert_allclose(states["disturbance_sample_time_s"], np.arange(30) * .002)
            restored = mujoco.MjModel.from_binary_path(str(destination / "model.mjb"))
            np.testing.assert_array_equal(restored.actuator_gainprm, env.model.actuator_gainprm)
            self.assertEqual(len(json.loads((destination / "planner.json").read_text())), 3)

    def test_bad_controller_retains_failure_and_does_not_overwrite_results(self):
        env = G1PhysicsEnv(drag_model="none", record_wind_history=True)
        controller = DiagnosticController(env)
        controller.act = lambda observation: np.full(env.model.nu, np.nan)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "run"
            result = run_episode(env, controller, duration=.1, output=destination, scenario="calm", seed=7)
            self.assertFalse(result["completed_requested_duration"])
            self.assertFalse(result["walking_success"])
            self.assertIn("invalid joint-position targets", result["failure_reason"])
            self.assertEqual(result["elapsed_simulation_s"], 0.)
            with self.assertRaises(FileExistsError):
                run_episode(env, controller, duration=.1, output=destination, scenario="calm", seed=7)


if __name__ == "__main__":
    unittest.main()
