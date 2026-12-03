import unittest

import mujoco
import numpy as np

from mpc.reference import G1WalkingReference, GoalSteeringReference


class GoalSteeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = GoalSteeringReference(
            duration=2.0, preview_padding=0.6, goal_offset=(0.6, 1.0), max_turn_per_step=0.18
        )

    def setUp(self):
        self.ref.reset()

    def observe_boundary(self, t, shift=(0.0, 0.0)):
        ref = self.ref
        row = ref.sample(t)
        soles = row["feet"][:, :2] + shift
        ref.update(t, row["qpos"][:2] + shift, row["yaw"], soles)
        return soles

    def test_anchored_support_turn_and_ik(self):
        r = self.ref
        anchor = self.observe_boundary(0.70, shift=(0.007, -0.009))
        query = np.array([0.70, 0.90, 1.05, 1.25, 1.35])
        poses = r.batch(query)
        np.testing.assert_allclose(poses["feet"][:-1, 0, :2], np.tile(anchor[0], (4, 1)), atol=1e-6)
        self.assertAlmostEqual(poses["yaw"][-1], 0.18)
        self.assertTrue(np.all(np.diff(poses["yaw"]) >= 0.0))
        same = r.sample(1.05)
        r.update(1.05, r.goal_xy.copy(), -0.8, anchor + 1.0)
        np.testing.assert_allclose(same["joint_targets"], r.sample(1.05)["joint_targets"])
        d = mujoco.MjData(r.model)
        soles = list(r.profile.sole_site_ids)
        for i, qpos in enumerate(poses["qpos"]):
            d.qpos[:] = qpos
            mujoco.mj_forward(r.model, d)
            np.testing.assert_allclose(d.site_xpos[soles], poses["feet"][i], atol=0.0015)
            np.testing.assert_allclose(d.subtree_com[r.profile.root_body_id], poses["com"][i], atol=1e-7)
            np.testing.assert_allclose(qpos[r.joint_qpos_indices], poses["joint_targets"][i])
            toe_yaw = np.arctan2(d.site_xmat[soles, 3], d.site_xmat[soles, 0])
            self.assertAlmostEqual(toe_yaw[0], 0.0, delta=0.015)
            if i == len(query) - 1:
                self.assertAlmostEqual(toe_yaw[1], 0.18, delta=0.015)
        self.assertEqual(r.metadata()["approximated_ik_frames"], 0)

    def test_goal_hold_and_reset(self):
        r = self.ref
        feet = r.gait.initial_feet[:, :2]
        r.update(0.7, r.goal_xy, 0.0, feet)
        stopped = r.batch([0.9, 1.0, 1.2])
        np.testing.assert_allclose(stopped["feet"][:, :, :2], np.tile(feet, (3, 1, 1)), atol=1e-8)
        np.testing.assert_allclose(stopped["feet"][:, :, 2], 0.0)
        self.assertTrue(stopped["stance"].all())
        r.reset()
        np.testing.assert_allclose(r.goal_xy - r.initial_qpos[:2], [0.6, 1.0])
        self.assertGreater(r.sample(1.1)["feet"][1, 2], 0.02)
        with self.assertRaises(ValueError):
            r.update(0.7, [0.0, 0.0], np.nan, feet)

    def test_zero_offset_holds_through_multiple_step_boundaries(self):
        r = GoalSteeringReference(duration=2.0, preview_padding=0.4, goal_offset=(0.0, 0.0))
        feet = r.gait.initial_feet
        for t in (0.0, 0.7, 1.35, 2.0):
            r.update(t, r.initial_qpos[:2], 0.0, feet[:, :2])
            rows = r.batch(t + np.array([0.0, 0.1, 0.2]))
            np.testing.assert_allclose(rows["feet"], np.repeat(feet[None], 3, axis=0), atol=1e-8)
            np.testing.assert_allclose(rows["yaw"], 0.0)
            self.assertTrue(rows["stance"].all())
        self.assertEqual(r.batch(np.array([]))["feet"].shape, (0, 2, 3))

    def test_straight_tracking_matches_geometry_and_start(self):
        r = GoalSteeringReference(duration=1.0, preview_padding=0.4, goal_offset=(2.0, 0.0))
        straight = G1WalkingReference(duration=1.0, preview_padding=0.4)
        np.testing.assert_array_equal(r.initial_qpos, straight.initial_qpos)
        t = np.array([0.4, 0.7, 0.90, 1.10, 1.22])
        rows, baseline = r.batch(t), straight.batch(t)
        np.testing.assert_allclose(rows["feet"], baseline["feet"], atol=1e-7)
        np.testing.assert_allclose(rows["com"], baseline["com"], atol=2e-6)
        np.testing.assert_allclose(rows["joint_targets"], baseline["joint_targets"], atol=1e-5)

    def test_first_observation_anchors_world_goal_and_rotates_startup(self):
        ref = self.ref
        yaw = np.pi / 2
        rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
        original = ref.batch([0.0, 0.4])
        ref.sample(1.2)  # Prime a nominal future step before the measurement.
        pos = np.array([2.0, 3.0])
        data = mujoco.MjData(ref.model)
        data.qpos[:] = ref.initial_qpos
        data.qpos[:2] = pos
        data.qpos[3:7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        mujoco.mj_forward(ref.model, data)
        soles = data.site_xpos[list(ref.profile.sole_site_ids), :2].copy()
        ref.update(0.0, pos, yaw, soles)
        goal = pos + [0.6, 1.0]
        np.testing.assert_allclose(ref.goal_xy, goal)
        rows = ref.batch([0.0, 0.4])
        np.testing.assert_allclose(rows["feet"][:, :, :2], np.repeat(soles[None], 2, axis=0), atol=1e-8)
        np.testing.assert_allclose(
            rows["com"][:, :2], pos + (original["com"][:, :2] - ref.initial_qpos[:2]) @ rotation.T, atol=1e-7
        )
        np.testing.assert_allclose(rows["qpos"][0, :2], pos, atol=1e-7)
        np.testing.assert_allclose(rows["yaw"], yaw)
        np.testing.assert_allclose(ref.sample(1.0)["feet"][0, :2], soles[0], atol=1e-7)
        ref.update(0.7, pos + [0.03, 0.0], yaw, soles)
        np.testing.assert_allclose(ref.goal_xy, goal)
        ref.reset()
        np.testing.assert_allclose(ref.goal_xy, ref.initial_qpos[:2] + [0.6, 1.0])
        np.testing.assert_allclose(ref.sample(0.0)["qpos"], original["qpos"][0], atol=1e-8)

    def test_ideal_kinematic_walk_turns_left_and_holds_at_goal(self):
        ref = GoalSteeringReference(duration=7.0, goal_offset=(0.64, 0.31), max_turn_per_step=0.22)
        d = mujoco.MjData(ref.model)
        soles = list(ref.profile.sole_site_ids)
        phases = []
        distances = []
        for event in range(9):
            t = ref.config.walk_start + event * ref.config.step_duration
            # Ideal tracking supplies the new phase's sole and pelvis poses
            # from forward kinematics; this is a reference test, not a rollout.
            d.qpos[:] = ref.sample(t)["qpos"]
            mujoco.mj_forward(ref.model, d)
            heading = np.arctan2(d.xmat[ref.profile.root_body_id, 3], d.xmat[ref.profile.root_body_id, 0])
            ref.update(t, d.qpos[:2], heading, d.site_xpos[soles, :2])
            phases.append(ref.sample(t + 0.4)["stance"].tolist())
            distances.append(np.linalg.norm(ref.goal_xy - d.qpos[:2]))
        self.assertEqual(phases[:4], [[True, False], [False, True]] * 2)
        self.assertEqual(phases[-3:], [[True, True]] * 3)
        self.assertGreater(d.qpos[1] - ref.initial_qpos[1], 0.2)
        self.assertGreater(heading, 0.2)
        self.assertLess(distances[-1], ref.goal_radius)
        self.assertLess(distances[-1], distances[0] * 0.1)
