"""Train an independent, direct-action SAC policy on the existing 14-action G1."""
import argparse, csv, json, time, math
from pathlib import Path
from datetime import datetime


def get_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('calm','wind'), default='calm')
    # G1_DIRECTION_V1: default inherits the checkpoint's command mode.
    p.add_argument('--straight_heading', action=argparse.BooleanOptionalAction, default=None)
    # G1_PATH_V1: inherit mode on warm start unless explicitly overridden.
    p.add_argument('--path_tracking', action=argparse.BooleanOptionalAction, default=None)
    # G1_HEADING_TRAIN_V1
    p.add_argument('--heading_gain', type=float, default=1.0)
    p.add_argument('--init_checkpoint', type=Path, help='Warm-start from a PURE SAC checkpoint; replay and curriculum restart')
    p.add_argument('--num_envs', type=int, default=256)
    p.add_argument('--steps', type=int, default=1000000)
    p.add_argument('--max_runtime_minutes', type=float, default=120.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--command_forward_mps', type=float, default=.5)
    # G1_COMMAND_CONDITIONING_V1: opt-in per-episode mission speed sampling.
    p.add_argument('--randomize_forward_command', action='store_true')
    p.add_argument('--command_min_mps', type=float, default=.25)
    p.add_argument('--command_max_mps', type=float, default=.75)
    p.add_argument('--command_center_probability', type=float, default=.25)
    p.add_argument('--history_len', type=int, default=4)
    p.add_argument('--learning_starts', type=int, default=131072)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--updates_per_step', type=int, default=4)
    p.add_argument('--replay_capacity', type=int, default=1048576)
    p.add_argument('--replay_strategy', choices=('uniform','balanced'), default='balanced')
    p.add_argument('--actor_lr', type=float, default=3e-4)
    p.add_argument('--preserve_alpha', action='store_true')
    # G1_DISTURBANCE_V1: opt-in reward and critic adaptation.
    p.add_argument('--forward_error_weight', type=float, default=0.)
    p.add_argument('--critic_warmup_updates', type=int, default=0)
    p.add_argument('--height_weight', type=float, default=.5)
    p.add_argument('--target_height', type=float, default=.72)
    p.add_argument('--flat_orientation_weight', type=float, default=-1.)
    p.add_argument('--gate_start_mps', type=float, default=4.)
    p.add_argument('--wind_max', type=float, default=42.)
    p.add_argument('--gate_increment_mps', type=float, default=2.)
    p.add_argument('--gate_success', type=float, default=.85)
    p.add_argument('--gate_min_episodes', type=int, default=128)
    p.add_argument('--gate_required_windows', type=int, default=2)
    p.add_argument('--gate_exposure_level', type=float, default=.65)
    p.add_argument('--gate_exposure_fraction', type=float, default=.4)
    p.add_argument('--gate_max_rmse', type=float, default=.25)
    p.add_argument('--gate_min_speed_fraction', type=float, default=.8)
    p.add_argument('--gate_min_height', type=float, default=.65)
    p.add_argument('--wind_min_fraction', type=float, default=.8)
    p.add_argument('--wind_calm_probability', type=float, default=.1)
    p.add_argument('--wind_pressure_coefficient', type=float, default=1.)
    p.add_argument('--wind_reference_height_m', type=float, default=10.)
    p.add_argument('--wind_shear_exponent', type=float, default=.14)
    p.add_argument('--wind_force_cap_n', type=float, default=0.)
    p.add_argument('--save_every', type=int, default=2500)
    p.add_argument('--log_every', type=int, default=250)
    p.add_argument('--video', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--video_length', type=int, default=200)
    p.add_argument('--video_interval', type=int, default=1000)
    p.add_argument('--video_headless', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--kit', action='store_true')
    a=p.parse_args()
    if a.stage=='wind' and a.init_checkpoint is None: p.error('Wind stage requires a validated calm-air pure SAC --init_checkpoint')
    if a.init_checkpoint is not None and not a.init_checkpoint.is_file(): p.error('Checkpoint not found')
    if min(a.num_envs,a.steps,a.history_len,a.batch_size,a.updates_per_step,a.save_every,a.log_every,a.replay_capacity)<1 or a.max_runtime_minutes<0 or a.learning_starts<1: p.error('Invalid training sizes or duration')
    if a.command_forward_mps<=0 or a.height_weight<0 or a.flat_orientation_weight>0: p.error('Invalid locomotion settings')
    if not 0<=a.gate_start_mps<=a.wind_max or a.gate_increment_mps<=0 or a.gate_min_episodes<1 or a.gate_required_windows<1: p.error('Invalid gate')
    if not all(0<=x<=1 for x in (a.gate_success,a.gate_exposure_level,a.gate_exposure_fraction,a.wind_calm_probability,a.wind_min_fraction,a.gate_min_speed_fraction)): p.error('Invalid gate fractions')
    if a.gate_max_rmse<=0 or a.gate_min_height<=0 or a.wind_reference_height_m<=0 or not 0<=a.wind_shear_exponent<=.5 or a.wind_pressure_coefficient<0 or a.wind_force_cap_n<0: p.error('Invalid physics or gate settings')
    if a.learning_starts>a.replay_capacity or a.batch_size>a.replay_capacity: p.error('Replay capacity too small')
    if not 0 <= a.forward_error_weight <= 100 or a.critic_warmup_updates < 0:
        p.error('Invalid disturbance-rejection settings')
    if a.randomize_forward_command:
        if not all(math.isfinite(x) for x in (a.command_min_mps, a.command_max_mps,
                a.command_forward_mps, a.command_center_probability)) or not (
                0 < a.command_min_mps < a.command_forward_mps < a.command_max_mps <= .8
                and 0 <= a.command_center_probability <= 1):
            p.error('Invalid randomized forward command range or center probability')
        if a.stage == 'wind' and a.gate_start_mps != a.wind_max:
            p.error('Use a fixed wind ceiling for the initial command-conditioning experiment')
    return a


def main():
    a=get_args(); app=None
    if a.kit:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True).app
    try: run(a)
    finally:
        if app is not None: app.close()


def run(a):
    import torch
    from g1_wind_sac_14.cfg import G1WindSACEnvCfg
    from g1_wind_sac_14.env import G1WindSACEnv
    from g1_wind_sac_14.sac import SACAgent,SACConfig,ReplayBuffer,BinnedReplayBuffer
    from g1_wind_sac_14.history import ObservationHistory
    from g1_wind_sac_14.audit import exclusive_outcomes,SuccessGatedWindCurriculum
    from g1_wind_sac_14.locomotion import FORMAT,fixed_forward_command,locomotion_success,shaped_reward,enable_straight_heading,DirectionTracker,directional_penalty,enable_path_tracking,cross_track_penalty,enable_command_conditioning
    from g1_wind_sac_14.robot_contract import contract_id,validate_checkpoint_contract,load_contract
    from g1_wind_sac_14.recording import configure_video,follow_robot_camera,camera_capture_active
    torch.manual_seed(a.seed)
    saved=None
    if a.init_checkpoint:
        saved=torch.load(a.init_checkpoint,map_location='cpu',weights_only=True)
        if saved.get('format')!=FORMAT: raise ValueError('Only pure SAC checkpoints are compatible; PPO/residual checkpoints are rejected.')
        validate_checkpoint_contract(saved)
        if saved['sac_cfg']['history_len']!=a.history_len: raise ValueError('History length differs from checkpoint')
    cfg=G1WindSACEnvCfg(); cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed
    if a.straight_heading is None:
        a.straight_heading = bool(saved and saved['training_args'].get('straight_heading', False))
    if a.stage == 'wind' and not a.straight_heading:
        raise ValueError('Validate a heading-controlled calm checkpoint before wind training')
    fixed_forward_command(cfg,a.command_forward_mps)
    if a.path_tracking is None:
        a.path_tracking = bool(saved and saved['training_args'].get('path_tracking', False))
    if a.path_tracking and not a.straight_heading:
        raise ValueError('Path tracking requires --straight_heading')
    if a.randomize_forward_command and not (a.path_tracking and a.straight_heading):
        raise ValueError('Command conditioning requires straight heading and path tracking')
    if not 0.0 < a.heading_gain <= 2.0:
        raise ValueError('heading_gain must be in (0, 2]')
    if a.straight_heading:
        enable_straight_heading(cfg)
        cfg.commands.base_velocity.heading_control_stiffness = a.heading_gain
    print('[PATH] path_tracking=', a.path_tracking, flush=True)
    print('[DIRECTION] straight_heading=', a.straight_heading, flush=True)
    cfg.rewards.flat_orientation_l2.weight=a.flat_orientation_weight
    wind=a.stage=='wind'
    cfg.wind_enable=wind; cfg.wind_model='panels'; cfg.wind_field='stochastic_gust'
    cfg.wind_max_mps=a.gate_start_mps if wind else 0.; cfg.wind_min_mps=a.wind_min_fraction*cfg.wind_max_mps
    cfg.wind_calm_probability=a.wind_calm_probability; cfg.wind_max_force_n=a.wind_force_cap_n
    cfg.wind_pressure_coefficient=a.wind_pressure_coefficient; cfg.wind_reference_height_m=a.wind_reference_height_m
    cfg.wind_shear_exponent=a.wind_shear_exponent; cfg.wind_resample_s=12.; cfg.wind_ramp_s=2.
    out=Path(__file__).resolve().parent/'runs'/'pure_sac'/a.stage/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True); (out/'run_config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    (out/'robot_manifest.json').write_text(json.dumps(load_contract(),indent=2))
    if a.video: configure_video(cfg,output_dir=out/'videos',video_length=a.video_length,video_interval=a.video_interval,fps=50,headless=a.video_headless,filename_prefix='train')
    env=G1WindSACEnv(cfg)
    try:
        env.capture_eval_telemetry=True
        raw,_=env.reset()
        direction=DirectionTracker(env,a.straight_heading)
        command_controller = None
        if a.randomize_forward_command:
            command_controller = enable_command_conditioning(env,a.command_forward_mps,
                a.command_min_mps,a.command_max_mps,a.command_center_probability,a.seed+104729)
            raw = env.observation_manager.compute()
        elif a.path_tracking: enable_path_tracking(env,a.command_forward_mps)
        hist=ObservationHistory(raw['policy'],a.history_len); obs=hist.flattened()
        odim=obs.shape[-1]; adim=env.action_manager.total_action_dim
        if (raw['policy'].shape[-1],adim)!=(84,14): raise RuntimeError('Unexpected robot observation/action interface')
        sc=SACConfig(history_len=a.history_len,learning_starts=a.learning_starts,batch_size=a.batch_size,updates_per_step=a.updates_per_step,replay_capacity=a.replay_capacity,actor_lr=a.actor_lr,critic_warmup_updates=a.critic_warmup_updates)
        if a.preserve_alpha:
            if saved is None:
                raise ValueError('--preserve_alpha requires --init_checkpoint')
            sc.alpha_init = math.exp(float(saved['agent']['log_alpha'].item()))
            if not math.isfinite(sc.alpha_init) or sc.alpha_init <= 0:
                raise ValueError('Invalid checkpoint alpha')
            print(f'[WARM START] Preserving checkpoint alpha={sc.alpha_init:.9g}', flush=True)
        agent=SACAgent(odim,adim,env.device,sc)
        if saved:
            if tuple(saved['dimensions'])!=(odim,adim): raise ValueError('Checkpoint dimensions differ')
            # Warm-start weights; alpha is optionally inherited. Optimizers and replay are fresh.
            agent.actor.load_state_dict(saved['agent']['actor']); agent.critic.load_state_dict(saved['agent']['critic']); agent.critic_target.load_state_dict(saved['agent']['critic_target'])
        if a.forward_error_weight and not a.straight_heading:
            raise ValueError('Longitudinal reward requires straight heading')
        balanced=wind and a.replay_strategy=='balanced'
        replay=(BinnedReplayBuffer if balanced else ReplayBuffer)(a.replay_capacity,odim,adim,torch.device(env.device))
        if balanced and a.learning_starts>min(r.capacity for r in replay.rings): raise ValueError('learning_starts exceeds single wind-bin capacity')
        gate=SuccessGatedWindCurriculum(a.gate_start_mps,a.wind_max,a.gate_increment_mps,a.gate_min_episodes,a.gate_success,a.gate_required_windows) if wind and a.gate_start_mps < a.wind_max else None
        def zeros(): return torch.zeros(a.num_envs,device=env.device)
        steps=zeros(); forward=zeros(); err=zeros(); height=zeros(); exposure=zeros(); crossing=zeros(); valid=torch.ones(a.num_envs,device=env.device,dtype=torch.bool)
        counts=dict(completed=0,falls=0,locomotion_successes=0,body_locomotion_successes=0,directional_successes=0,strict_directional_successes=0); started=time.monotonic(); metrics={}
        def save(k):
            path=out/f'sac_{k}.pt'; torch.save(dict(format=FORMAT,stage=a.stage,step=k,robot_contract_sha256=contract_id(),dimensions=(odim,adim),sac_cfg=vars(sc),agent=agent.state_dict(),training_args={key:str(v) if isinstance(v,Path) else v for key,v in vars(a).items()},wind_ceiling=env.cfg.wind_max_mps,note='Weights/optimizers only; no replay, simulator or exact resume state.'),path); print('[SAVED]',path,flush=True)
        print(f'[PURE SAC] stage={a.stage} obs={odim} actions={adim}; no teacher; output={out}',flush=True)
        fields=['step','total_transitions','replay_size','sac_updates','raw_reward','learning_reward','forward_mps','velocity_rmse_mps','pelvis_height_m','mean_lean_deg','mean_foot_separation_m','mean_knee_separation_m','crossing_fraction','completed','falls','locomotion_successes','body_locomotion_successes','directional_successes','mean_heading_error_deg','world_velocity_rmse_mps','wind_ceiling_mps','torso_wind_mps','net_force_n','alpha','critic_loss','actor_loss','action_rms','gate_advanced','strict_directional_successes','world_forward_mps','forward_error_rmse_mps','forward_penalty','actor_entropy','actor_log_std_mean','actor_update_enabled']
        if command_controller is not None:
            fields += ['target_forward_mps','target_min_mps','target_max_mps']
            for band in ('low','center','high'):
                for metric in ('completed','falls','strict_successes'):
                    key = f'command_{band}_{metric}'
                    fields.append(key); counts[key] = 0
        with (out/'train_metrics.csv').open('w',newline='') as file:
            writer=csv.DictWriter(file,fieldnames=fields); writer.writeheader()
            for k in range(1,a.steps+1):
                if a.video and camera_capture_active(k-1,a.video_length,a.video_interval): follow_robot_camera(env)
                with torch.no_grad():
                    # env.step may reset and resample a new target. Retain the OLD
                    # mission speed for reward, metrics and terminal transition.
                    target = (command_controller.target_speed.clone() if command_controller is not None
                              else a.command_forward_mps)
                    action=agent.act(obs); nominal=env._wind_speed.clone()
                    nxt,rew,term,trunc,extra=env.step(action); falls,timeouts,done=exclusive_outcomes(term,trunc)
                    t=extra['wind_eval_telemetry']; v=t['root_lin_vel_b_mps']; z=t['root_pos_local_m'][:,2]
                    error=(v[:,0]-target).square()+v[:,1].square()
                    # Same pre-reset finite-difference path-frame velocity as DirectionTracker.
                    vf, _ = direction._project((t['root_pos_local_m'][:, :2] - direction.previous) / env.step_dt)
                    forward_error_sq = (vf - target).square()
                    theta, world_error=direction.update(t,torch.ones_like(done,dtype=torch.bool),target)
                    steps+=1; forward+=v[:,0]; err+=error; height+=z
                    crossed=(t['foot_separation_m']<0)|(t['knee_separation_m']<0)
                    crossing+=crossed.float()
                    success=locomotion_success(falls,timeouts,steps,forward,err,height,target,a.gate_min_speed_fraction,a.gate_max_rmse,a.gate_min_height)
                    success &= crossing <= .01 * steps
                    body_success=success.clone()
                    directional_success=body_success & direction.directional_ok(steps,target,a.gate_min_speed_fraction,a.gate_max_rmse)
                    counts['body_locomotion_successes']+=int(body_success.sum())
                    counts['directional_successes']+=int(directional_success.sum())
                    mean_world_forward = direction.progress / (steps.clamp_min(1) * env.step_dt)
                    strict = directional_success & (mean_world_forward <= 1.2 * target)
                    counts['strict_directional_successes']+=int(strict.sum())
                    if command_controller is not None:
                        low = target < .8*a.command_forward_mps
                        high = target > 1.2*a.command_forward_mps
                        for band, mask in (('low',low),('center',~(low|high)),('high',high)):
                            counts[f'command_{band}_completed'] += int((done & mask).sum())
                            counts[f'command_{band}_falls'] += int((falls & mask).sum())
                            counts[f'command_{band}_strict_successes'] += int((strict & mask).sum())
                    if a.straight_heading: success=directional_success
                    if gate:
                        exposure+=(nominal>=a.gate_exposure_level*gate.ceiling).float()
                        eligible=done & valid & ((exposure>=a.gate_exposure_fraction*steps)|falls)
                        gate.add_completed(~success,eligible)
                    counts['completed']+=int(done.sum()); counts['falls']+=int(falls.sum()); counts['locomotion_successes']+=int(success.sum())
                    for x in (steps,forward,err,height,exposure,crossing): x[done]=0
                    valid[done]=True
                    learn=shaped_reward(rew,z,env.step_dt,a.height_weight,a.target_height)
                    if a.straight_heading: learn=learn-directional_penalty(theta,world_error,env.step_dt)
                    if a.path_tracking: learn=learn-cross_track_penalty(direction.lateral,env.step_dt)
                    forward_penalty = env.step_dt * a.forward_error_weight * forward_error_sq.clamp(max=1.)
                    learn = learn - forward_penalty
                    direction.reset(done)
                    final=extra['final_obs']['policy'] if bool(done.any()) else None
                    terminal,new=hist.advance(nxt['policy'],done,final)
                    next_obs=torch.where(done[:,None],terminal,new)
                    if balanced: replay.add(obs,action,learn,next_obs,falls,wind_mps=nominal)
                    else: replay.add(obs,action,learn,next_obs,falls)
                    obs=new
                if replay.size>=max(a.learning_starts,a.batch_size):
                    for _ in range(a.updates_per_step): metrics=agent.update(replay.sample(a.batch_size))
                advanced=False
                if k%a.log_every==0:
                    decision=gate.check() if gate else None
                    if decision and decision.advanced:
                        advanced=True; env.cfg.wind_max_mps=gate.ceiling; env.cfg.wind_min_mps=a.wind_min_fraction*gate.ceiling
                        # Exclude already-started episodes from the next stage's window.
                        valid[:]=False
                    row=dict(step=k,total_transitions=k*a.num_envs,replay_size=replay.size,sac_updates=agent.num_updates,raw_reward=float(rew.mean()),learning_reward=float(learn.mean()),forward_mps=float(v[:,0].mean()),velocity_rmse_mps=float(error.mean().sqrt()),pelvis_height_m=float(z.mean()),mean_lean_deg=float(t['lean_deg'].mean()),mean_foot_separation_m=float(t['foot_separation_m'].mean()),mean_knee_separation_m=float(t['knee_separation_m'].mean()),crossing_fraction=float(crossed.float().mean()),**counts,wind_ceiling_mps=env.cfg.wind_max_mps,torso_wind_mps=float(t['wind_torso_world_mps'].norm(dim=-1).mean()),net_force_n=float(t['wind_net_force_world_n'].norm(dim=-1).mean()),gate_advanced=int(advanced))
                    row.update(mean_heading_error_deg=float(torch.rad2deg(theta.abs()).mean()),world_velocity_rmse_mps=float(world_error.mean().sqrt()))
                    row.update(world_forward_mps=float(vf.mean()),forward_error_rmse_mps=float(forward_error_sq.mean().sqrt()),forward_penalty=float(forward_penalty.mean()))
                    if command_controller is not None:
                        row.update(target_forward_mps=float(target.mean()),
                                   target_min_mps=float(target.min()),target_max_mps=float(target.max()))
                    row.update({key:metrics.get(key,'') for key in ('alpha','critic_loss','actor_loss','action_rms','actor_entropy','actor_log_std_mean','actor_update_enabled')}); writer.writerow(row); file.flush()
                    print(f"step={k} reward={row['raw_reward']:.4f} forward={row['forward_mps']:.3f} rmse={row['velocity_rmse_mps']:.3f} height={row['pelvis_height_m']:.3f} success={counts['locomotion_successes']}/{counts['completed']} wind={env.cfg.wind_max_mps:g} updates={agent.num_updates}",flush=True)
                stop=bool(a.max_runtime_minutes and time.monotonic()-started>=60*a.max_runtime_minutes)
                if k%a.save_every==0 or k==a.steps or stop: save(k)
                if stop: break
        print('[DONE]',out,flush=True)
    finally: env.close()

if __name__=='__main__': main()
