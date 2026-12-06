"""V5 wind environment with the reconstructed 29-joint / 14-action Playground G1."""
from isaaclab.utils import configclass
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg, RewardTermCfg
from isaaclab.envs import mdp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import UsdFileCfg
from .robot_contract import ACTIVE, HELD, ASSET_DIR, load_contract
from isaaclab_tasks.core.velocity.config.g1.flat_env_cfg import G1FlatEnvCfg


@configclass
class G1WindSACEnvCfg(G1FlatEnvCfg):
    # Public scalar controls to override with Isaac Lab config overrides.
    wind_enable: bool = True
    wind_min_mps: float = 0.0
    wind_max_mps: float = 2.0  # keep small initially; raise gradually after baseline checks
    wind_calm_probability: float = 0.2
    wind_resample_s: float = 6.0
    wind_ramp_s: float = 1.0
    wind_rho: float = 1.225
    wind_cd_area: float = 0.43
    # Optional max force safety guard for debugging (N); does not correspond to physical saturation.
    wind_max_force_n: float = 60.0  # legacy torso mode. Set <= 0 to remove cap.
    wind_model: str = "torso"  # torso=legacy; panels=per-body box-pressure proxy
    wind_field: str = "uniform"  # uniform, gust, stochastic_gust, vortex
    wind_fixed_heading_deg: float = -1.0  # negative = random heading
    wind_gust_amplitude_mps: float = 0.0
    wind_gust_period_s: float = 3.0
    wind_gust_sigma_fraction: float = 0.15  # synthetic stationary OU turbulence (fraction of local mean speed)
    wind_gust_tau_s: float = 0.8  # autocorrelation time [s], not an empirical hurricane constant
    wind_vortex_core_radius_m: float = 4.0
    wind_vortex_inflow_fraction: float = 0.1
    wind_pressure_coefficient: float = 1.0
    wind_reference_height_m: float = 10.0  # NHC sustained wind classification at 10 m
    wind_shear_exponent: float = 0.0  # 0 = no shear (legacy / benchmark). Storm preset chooses 0.14.
    wind_shear_min_height_m: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        # Direct construction skips Isaac Lab CLI preset resolution. Select the
        # concrete Newton MJWarp preset used by stock G1-Flat playback.
        self.sim.physics = self.sim.physics.newton_mjwarp
        self.compute_final_obs = True  # needed to bootstrap on time-limit truncation with SAC
        model = load_contract()
        if model.get("leg_collision_revision") != 1:
            raise RuntimeError("Regenerate robot with updated prepare_robot.py and convert_robot.py before training.")
        usd = ASSET_DIR / model.get('usd_path', 'NOT_CONVERTED')
        if not usd.is_file():
            raise FileNotFoundError('Run convert_robot.py before training.')
        robot = self.scene.robot
        # Retain the locomotion task, but replace the robot USD and all actuator groups.
        robot.spawn = UsdFileCfg(usd_path=str(usd), activate_contact_sensors=True)
        # MJCF conversion nests rigid links below Robot; match their full paths in Newton.
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/.*"
        # Catch falls even if the imported pelvis has no collision geometry.
        # Flat terrain only; 0.45 m matches the reference RL fall threshold.
        self.terminations.pelvis_below_minimum = TerminationTermCfg(
            func=mdp.root_height_below_minimum, params={"minimum_height": 0.45})
        robot.init_state.pos = (0., 0., .755)
        robot.init_state.joint_pos = model['nominal_pose']
        robot.init_state.joint_vel = {'.*': 0.0}
        robot.actuators = {}
        for name, spec in model['joints'].items():
            robot.actuators[name] = ImplicitActuatorCfg(
                joint_names_expr=[name], stiffness=spec['kp'],
                damping=spec['kv'], viscous_friction=spec['passive_damping'],
                armature=spec['armature'], friction=spec['friction'],
                joint_effort_limit=spec['torque_limit'])
        self.actions.joint_pos.joint_names = list(ACTIVE)
        self.actions.joint_pos.preserve_order = True
        # Preserve the Isaac Lab action scaling and velocity-tracking reward family.
        # Restrict stock reward selectors to joints that exist on this robot.
        self.rewards.joint_deviation_arms.params['asset_cfg'] = SceneEntityCfg('robot', joint_names=list(HELD[1:]))
        self.rewards.joint_deviation_fingers = None
        from .leg_collision import leg_crossing_penalty
        self.rewards.leg_crossing = RewardTermCfg(func=leg_crossing_penalty, weight=-0.5)
        self.rewards.joint_deviation_torso.params['asset_cfg'] = SceneEntityCfg('robot', joint_names=list(HELD[:1]))
        # No stock mass/gain randomization overrides of the imported robot.
        self.events.add_base_mass = None
        self.episode_length_s = 20.0
        self.sim.dt = .002
        self.decimation = 10
        self.sim.render_interval = 10
        # Remove other base disturbances to isolate the wind effect during initial experiments.
        self.events.push_robot = None
        self.events.base_external_force_torque = None
        # Change only command distribution (not observation definition).
        # Training on yaw+forward trajectories still uses the stock 3-component command observation.
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.25, 0.25)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)

