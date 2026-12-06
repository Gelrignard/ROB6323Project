import unittest

import numpy as np

from mpc.reference import GoalSteeringReference


class LateralRecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nominal = GoalSteeringReference(goal_offset=(2., 0.), duration=2.)
        cls.recovery = GoalSteeringReference(goal_offset=(2., 0.), duration=2., step_width_m=.28,
                                             lateral_recovery_gain=.65, max_lateral_step_adjustment_m=.10,
                                             force_lean_gain=.65)

    def step(self, ref, lateral_speed, lateral_force, yaw=0.):
        ref.reset()
        xy = ref.initial_qpos[:2]
        forward = np.array([np.cos(yaw), np.sin(yaw)])
        lateral = np.array([-np.sin(yaw), np.cos(yaw)])
        # First observation aligns the initial sole/yaw reference.
        soles = xy + np.column_stack((forward, lateral)).dot((ref._nominal_soles - xy).T).T
        ref.update(0., xy, yaw, soles)
        ref.goal_xy = xy + 2. * forward
        start = ref.config.walk_start
        nominal_sway_speed = ref.gait.sample(start)["com_ref"][3]
        ref.update(start, xy, yaw, soles, pelvis_velocity_xy=(nominal_sway_speed + lateral_speed) * lateral,
                   inferred_force_xy=lateral_force * lateral)
        first = ref._steps[0]
        return float((first.landing - soles[0]) @ lateral), first.lateral_lean_m

    def test_widening_changes_touchdown_but_not_initial_pose(self):
        np.testing.assert_array_equal(self.nominal.initial_qpos, self.recovery.initial_qpos)
        self.assertAlmostEqual(self.step(self.nominal, 2., 20.)[0], -self.nominal.profile.step_width)
        self.assertAlmostEqual(self.step(self.recovery, 0., 0.)[0], -.28)

    def test_recovery_tracks_lateral_motion_and_push_in_walking_frame(self):
        ref = self.recovery
        for yaw in (0., np.pi/2):
            width, lean = self.step(ref, .1, 10., yaw=yaw)
            shift = 10. / (ref.profile.mass * ref._omega**2)
            self.assertAlmostEqual(width, -.28 + .65 * (.1 / ref._omega + shift))
            self.assertAlmostEqual(lean, -.65 * shift)
            wide, _ = self.step(ref, -50., 0., yaw=yaw)
            narrow, _ = self.step(ref, 50., 0., yaw=yaw)
            self.assertAlmostEqual(wide, -.38)
            self.assertAlmostEqual(narrow, -.18)

    def test_hold_leaves_both_feet_planted_and_has_no_recovery_lean(self):
        r = self.recovery
        r.reset()
        r.update(r.config.walk_start, r.goal_xy.copy(), 0., r._nominal_soles,
                 pelvis_velocity_xy=[0., 1.], inferred_force_xy=[0., 40.])
        first = r._steps[0]
        self.assertTrue(first.hold)
        self.assertEqual(first.lateral_lean_m, 0.)
        _, feet, _, _, planted, _ = r._targets(first, 0, r.config.walk_start + .4)
        self.assertTrue(planted.all())
        np.testing.assert_allclose(feet[:, :2], r._nominal_soles)


if __name__ == "__main__":
    unittest.main()
