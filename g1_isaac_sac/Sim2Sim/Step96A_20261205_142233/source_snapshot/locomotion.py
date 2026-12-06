"""Shared direct-SAC task settings and episode-level locomotion checks."""
import torch

FORMAT = 'g1_wind_pure_sac_14_v1'

def fixed_forward_command(cfg, speed):
    cmd = cfg.commands.base_velocity
    cmd.ranges.lin_vel_x = (speed, speed)
    cmd.ranges.lin_vel_y = (0., 0.)
    cmd.ranges.ang_vel_z = (0., 0.)
    cmd.resampling_time_range = (3600., 3600.)
    for name in ('rel_standing_envs', 'rel_heading_envs'):
        if hasattr(cmd, name): setattr(cmd, name, 0.)
    if hasattr(cmd, 'heading_command'): cmd.heading_command = False

def locomotion_success(falls, timeouts, steps, forward_sum, error_sq_sum, height_sum,
                       command, min_speed_fraction=.8, max_rmse=.25, min_height=.65):
    n = steps.clamp_min(1)
    return (~falls & timeouts & (forward_sum / n >= command * min_speed_fraction)
            & ((error_sq_sum / n).sqrt() <= max_rmse)
            & (height_sum / n >= min_height))

def shaped_reward(reward, height, dt, height_weight, target_height):
    # Penalize low pelvis only; scale as a per-second penalty like Isaac Lab rewards.
    return reward - dt * height_weight * ((target_height - height).clamp_min(0.) / .2).square()

# G1_DIRECTION_V1
# Native heading command uses world +X; the three command channels stay unchanged.
def enable_straight_heading(cfg):
    cmd = cfg.commands.base_velocity
    for attr in ('heading_command', 'rel_heading_envs', 'heading_control_stiffness'):
        if not hasattr(cmd, attr):
            raise RuntimeError(f'Native velocity command missing {attr}')
    if not hasattr(cmd.ranges, 'heading'):
        raise RuntimeError('Native velocity command has no heading range')
    cmd.heading_command = True
    cmd.rel_heading_envs = 1.0
    cmd.heading_control_stiffness = 1.0
    cmd.ranges.heading = (0.0, 0.0)
    # Do not clamp the corrective yaw command to zero.
    cmd.ranges.ang_vel_z = (-0.8, 0.8)
    # Align initial yaw with the world +X target; leave all other reset noise unchanged.
    event = getattr(cfg.events, 'reset_base', None)
    if event is None or 'pose_range' not in event.params:
        raise RuntimeError('Cannot locate reset_base pose_range; inspect installed reset event')
    event.params['pose_range'] = dict(event.params['pose_range'], yaw=(0.0, 0.0))


def _as_tensor(x):
    return x.torch if hasattr(x, 'torch') else x


def root_yaw_rad(robot):
    # Isaac Lab 3.0 stores quaternions in XYZW order.
    data = robot.data
    q = getattr(data, 'root_link_quat_w', None)
    if q is None:
        q = getattr(data, 'root_quat_w', None)
    if q is None:
        raise RuntimeError('Cannot locate world-frame root quaternion')
    q = _as_tensor(q)
    x, y, z, w = q.unbind(dim=-1)
    return torch.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))


def _wrap_angle(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


class DirectionTracker:
    """Track the first/pre-reset pose of each rollout in a fixed path frame.

    Legacy policy: reference is the initial yaw (no command changes).
    Heading-controlled policy: reference is world +X (target yaw = 0).
    """
    def __init__(self, env, straight_heading):
        self.env = env
        self.straight_heading = bool(straight_heading)
        self.origin, yaw = self._snapshot()
        self.reference = torch.zeros_like(yaw) if self.straight_heading else yaw.clone()
        self.previous = self.origin.clone()
        self.progress = torch.zeros_like(yaw)
        self.lateral = torch.zeros_like(yaw)
        self.abs_heading_sum = torch.zeros_like(yaw)
        self.world_error_sum = torch.zeros_like(yaw)
        self.latest_yaw = yaw.clone()

    def _snapshot(self):
        robot = self.env.scene['robot']
        xy = (_as_tensor(robot.data.root_pos_w) - _as_tensor(self.env.scene.env_origins))[:, :2]
        return xy.detach().clone(), root_yaw_rad(robot).detach().clone()

    def _project(self, xy):
        c, s = self.reference.cos(), self.reference.sin()
        return c*xy[:, 0] + s*xy[:, 1], -s*xy[:, 0] + c*xy[:, 1]

    def update(self, telemetry, active, command):
        xy = telemetry['root_pos_local_m'][:, :2]
        yaw = telemetry['root_yaw_rad']
        theta = _wrap_angle(yaw - self.reference)
        f, l = self._project(xy - self.origin)
        vf, vl = self._project((xy - self.previous) / self.env.step_dt)
        error = (vf - command).square() + vl.square()
        self.progress = torch.where(active, f, self.progress)
        self.lateral = torch.where(active, l, self.lateral)
        self.latest_yaw = torch.where(active, yaw, self.latest_yaw)
        self.abs_heading_sum += torch.where(active, theta.abs(), 0.)
        self.world_error_sum += torch.where(active, error, 0.)
        self.previous = torch.where(active[:, None], xy, self.previous)
        return theta, error

    def directional_ok(self, steps, command, speed_fraction=.8, max_rmse=.25):
        n = steps.clamp_min(1)
        return ((self.progress >= command * speed_fraction * steps * self.env.step_dt)
                & (self.lateral.abs() <= .5)
                & (torch.rad2deg(self.abs_heading_sum / n) <= 10.)
                & ((self.world_error_sum / n).sqrt() <= max_rmse))

    def reset(self, done):
        if not bool(done.any()):
            return
        xy, yaw = self._snapshot()  # env.step has returned the post-reset state
        self.origin[done] = xy[done]
        self.previous[done] = xy[done]
        self.reference[done] = 0. if self.straight_heading else yaw[done]
        self.latest_yaw[done] = yaw[done]
        for x in (self.progress, self.lateral, self.abs_heading_sum, self.world_error_sum):
            x[done] = 0.


def directional_penalty(theta, world_error, dt):
    # Initial experimental coefficients, scaled per second like existing rewards.
    # Clip velocity error to limit reward spikes during falls.
    return dt * ((1.0 - theta.cos()) + .5 * world_error.clamp(max=4.0))

# G1_PATH_V1
# Command-level feedback, not a joint-action controller. World +X remains the path.
class CrossTrackController:
    def __init__(self, env, speed, gain=.5, max_lateral=.25):
        self.env = env
        self.speed = float(speed)
        self.gain = float(gain)
        self.max_lateral = float(max_lateral)
        self.origin_y = self._y().detach().clone()
        self.pending_reset = torch.zeros_like(self.origin_y, dtype=torch.bool)

    def _y(self):
        return _as_tensor(self.env.scene['robot'].data.root_pos_w)[:, 1]

    def mark_reset(self, ids):
        self.pending_reset[ids] = True

    def _forward_reference(self, reset):
        return self.speed

    def update(self):
        y = self._y()
        speed = self._forward_reference(self.pending_reset)
        self.origin_y = torch.where(self.pending_reset, y, self.origin_y)
        self.pending_reset.zero_()
        yaw = root_yaw_rad(self.env.scene['robot'])
        vx, vy = cross_track_command(y - self.origin_y, yaw, speed,
                                     self.gain, self.max_lateral)
        cmd = _as_tensor(self.env.command_manager.get_command('base_velocity'))
        if not isinstance(cmd, torch.Tensor) or cmd.shape != (y.numel(), 3):
            raise RuntimeError('Expected mutable N x 3 base_velocity command tensor')
        cmd[:, 0] = vx
        cmd[:, 1] = vy
        # Native heading command continues to own channel 2.
        actual = _as_tensor(self.env.command_manager.get_command('base_velocity'))
        if not torch.equal(actual[:, :2], cmd[:, :2]):
            raise RuntimeError('Velocity command update did not persist')


def cross_track_command(lateral, yaw, speed, gain=.5, max_lateral=.25):
    vy_world = (-gain * lateral).clamp(-max_lateral, max_lateral)
    c, s = yaw.cos(), yaw.sin()
    # Rotate the desired world-frame translation into the horizontal body frame.
    return c*speed+s*vy_world, -s*speed+c*vy_world


def enable_path_tracking(env, speed):
    # Called immediately after env.reset(); initial lateral error is zero.
    env._path_controller = CrossTrackController(env, speed)


# G1_LONGITUDINAL_PI_V1: evaluation-only longitudinal reference feedback.
class LongitudinalPIController(CrossTrackController):
    """World +X velocity feedback; no wind state or joint-action correction."""
    def __init__(self, env, speed, kp=.5, ki=.25, tau=.4,
                 max_correction=.15, slew_rate=.30, settle_s=.5):
        import math
        values = (speed, kp, ki, tau, max_correction, slew_rate, settle_s)
        if not all(math.isfinite(v) for v in values) or not (
            speed > max_correction > 0 and kp >= 0 and ki >= 0
            and tau > 0 and slew_rate > 0 and settle_s >= 0
        ):
            raise ValueError('Invalid longitudinal PI settings')
        super().__init__(env, speed)
        self.kp, self.ki, self.tau = kp, ki, tau
        self.max_correction, self.slew_rate, self.settle_s = max_correction, slew_rate, settle_s
        self.previous_x = self._x().detach().clone()
        self.filtered_vx = torch.full_like(self.previous_x, self.speed)
        self.raw_vx = self.filtered_vx.clone()
        self.integral = torch.zeros_like(self.previous_x)  # integral contribution, m/s
        self.correction = torch.zeros_like(self.previous_x)
        self.age = torch.zeros_like(self.previous_x)
        self.active = torch.zeros_like(self.previous_x, dtype=torch.bool)
        self.saturated = torch.zeros_like(self.active)
        self.reference_vx = self.filtered_vx.clone()

    def _x(self):
        return _as_tensor(self.env.scene['robot'].data.root_pos_w)[:, 0]

    @torch.no_grad()
    def _forward_reference(self, reset):
        import math
        dt = float(self.env.step_dt)
        x = self._x()
        # Automatic reset already happened. Never differentiate across a reset.
        raw = torch.where(reset, self.speed, (x - self.previous_x) / dt)
        self.previous_x.copy_(x)
        self.raw_vx.copy_(raw)
        self.age.copy_(torch.where(reset, 0., self.age + dt))
        beta = -math.expm1(-dt / self.tau)
        filt = self.filtered_vx + beta * (raw - self.filtered_vx)
        self.filtered_vx.copy_(torch.where(reset, self.speed, filt))
        active = (~reset) & (self.age >= self.settle_s - 1e-6)
        self.active.copy_(active)
        error = self.speed - self.filtered_vx
        lim = self.max_correction
        old_i = torch.where(active, self.integral, 0.)
        proposed_i = (old_i + self.ki * error * dt).clamp(-lim, lim)
        proposed = self.kp * error + proposed_i
        # Conditional integration: freeze only if error pushes farther into saturation.
        block = ((proposed > lim) & (error > 0)) | ((proposed < -lim) & (error < 0))
        i = torch.where(block, old_i, proposed_i)
        self.integral.copy_(torch.where(active, i, 0.))
        u = self.kp * error + self.integral
        self.saturated.copy_(active & (u.abs() >= lim))
        target = u.clamp(-lim, lim)
        delta = (target - self.correction).clamp(-self.slew_rate * dt, self.slew_rate * dt)
        self.correction.copy_(torch.where(active, (self.correction + delta).clamp(-lim, lim), 0.))
        self.reference_vx.copy_(self.speed + self.correction)
        return self.reference_vx

    def trace(self, valid):
        # Values correspond to the NEXT policy observation, not the previous action.
        return torch.stack((self.raw_vx, self.filtered_vx, self.reference_vx,
                            self.integral, self.saturated.float(), self.active.float(),
                            valid.float()), dim=-1)


def enable_longitudinal_feedback(env, speed, **kwargs):
    env._path_controller = LongitudinalPIController(env, speed, **kwargs)


# G1_COMMAND_CONDITIONING_V1
class EpisodeSpeedController(CrossTrackController):
    """One world-frame mission speed per episode; no longitudinal PI in training."""
    def __init__(self, env, speed, minimum, maximum, center_probability, seed):
        super().__init__(env, speed)
        self.minimum, self.maximum = float(minimum), float(maximum)
        self.center_probability = float(center_probability)
        self.generator = torch.Generator(device=self.origin_y.device)
        self.generator.manual_seed(int(seed))
        self.target_speed = self._sample(self.origin_y.numel())

    def _sample(self, n):
        u = torch.rand(n, device=self.origin_y.device, generator=self.generator)
        center = torch.rand(n, device=self.origin_y.device, generator=self.generator)
        target = self.minimum + (self.maximum - self.minimum) * u
        return torch.where(center < self.center_probability, self.speed, target)

    def _forward_reference(self, reset):
        ids = reset.nonzero(as_tuple=True)[0]
        if ids.numel():
            self.target_speed[ids] = self._sample(ids.numel())
        return self.target_speed


def enable_command_conditioning(env, speed, minimum, maximum, center_probability, seed):
    controller = EpisodeSpeedController(env, speed, minimum, maximum, center_probability, seed)
    env._path_controller = controller
    controller.update()  # write the initial commands BEFORE first actor observation
    return controller


def cross_track_penalty(lateral, dt):
    # Experimental penalty, normalized by the existing 0.5 m tolerance.
    return dt * .25 * (lateral / .5).square().clamp(max=4.)

