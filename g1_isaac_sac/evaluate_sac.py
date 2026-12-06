"""Evaluate direct SAC at fixed wind speeds and a fixed forward walking command."""
import argparse, csv, json, math
from datetime import datetime
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    # G1_PATH_V1: optional evaluation-only command ablation.
    p.add_argument('--path_tracking', action=argparse.BooleanOptionalAction, default=None)
    # G1_LONGITUDINAL_PI_V1: explicit opt-in, never inherited from a checkpoint.
    p.add_argument('--longitudinal_feedback', action='store_true')
    p.add_argument('--pi_kp', type=float, default=.5)
    p.add_argument('--pi_ki', type=float, default=.25)
    p.add_argument('--pi_tau', type=float, default=.4)
    p.add_argument('--pi_max_correction', type=float, default=.15)
    p.add_argument('--pi_slew_rate', type=float, default=.30)
    p.add_argument('--pi_settle_s', type=float, default=.5)
    p.add_argument('--baseline_checkpoint',type=Path,help='Optional calm-air pure SAC checkpoint for comparison')
    p.add_argument('--wind_speeds',type=float,nargs='+',default=[0.,10.,20.,30.,42.])
    p.add_argument('--num_envs',type=int,default=16)
    p.add_argument('--steps',type=int,default=1000,help='One fixed-horizon rollout; max 1000 steps (20 s)')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--command_forward_mps',type=float,default=.5)
    p.add_argument('--heading_deg',type=float,default=0.)
    p.add_argument('--gust_fraction',type=float,default=0.)
    p.add_argument('--gust_period_s',type=float,default=8.)
    p.add_argument('--video',action='store_true')
    p.add_argument('--video_at_wind',type=float,default=0.)
    p.add_argument('--video_length',type=int,default=1000)
    p.add_argument('--kit',action='store_true')
    # G1_HEADING_GAIN_V1
    p.add_argument('--heading_gain', type=float, default=1.0)
    a=p.parse_args()
    if not 0 < a.heading_gain <= 4.0:
        p.error('heading_gain must be in (0, 4]')
    if a.longitudinal_feedback:
        if not all(math.isfinite(x) for x in (a.command_forward_mps, a.pi_kp,
                a.pi_ki, a.pi_tau, a.pi_max_correction, a.pi_slew_rate, a.pi_settle_s)) or not (
                a.command_forward_mps > a.pi_max_correction > 0 and a.pi_kp >= 0
                and a.pi_ki >= 0 and a.pi_tau > 0 and a.pi_slew_rate > 0 and a.pi_settle_s >= 0):
            p.error('Invalid longitudinal PI settings')
        if a.path_tracking is False or a.baseline_checkpoint is not None:
            p.error('PI requires path tracking; evaluate one checkpoint per invocation')
    if not 1<=a.steps<=1000 or a.num_envs<1 or any(w<0 for w in a.wind_speeds) or a.command_forward_mps<=0 or a.gust_fraction<0 or a.gust_period_s<=0: p.error('Invalid evaluation settings')
    if a.video and not 1<=a.video_length<=a.steps: p.error('Video length must be between 1 and steps')
    app=None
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
    from g1_wind_sac_14.sac import SACAgent,SACConfig
    from g1_wind_sac_14.history import ObservationHistory
    from g1_wind_sac_14.audit import exclusive_outcomes
    from g1_wind_sac_14.locomotion import FORMAT,fixed_forward_command,locomotion_success,shaped_reward,enable_straight_heading,DirectionTracker,directional_penalty,enable_path_tracking,cross_track_penalty,enable_longitudinal_feedback
    from g1_wind_sac_14.robot_contract import validate_checkpoint_contract
    from g1_wind_sac_14.recording import configure_video,follow_robot_camera,camera_capture_active
    cases=[('sac',a.checkpoint)]
    if a.baseline_checkpoint: cases.insert(0,('calm_sac',a.baseline_checkpoint))
    loaded=[]
    for label,path in cases:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        if ck.get('format')!=FORMAT: raise ValueError('Expected direct SAC checkpoint; residual/PPO checkpoints are incompatible')
        validate_checkpoint_contract(ck); loaded.append((label,ck))
    # Use the same physical wind settings for every controller in the comparison.
    settings=loaded[-1][1]['training_args']
    out=Path(__file__).resolve().parent/'runs'/'pure_sac'/'evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    (out/'experiment.json').write_text(json.dumps(dict(args=vars(a),wind_settings={k:settings[k] for k in ('wind_reference_height_m','wind_shear_exponent','wind_pressure_coefficient','wind_force_cap_n')},note='Fixed horizon; first episode only, post-fall steps excluded from kinematic metrics. At zero wind external aerodynamics disabled, matching calm training. Positive wind uses prescribed deterministic field.'),default=str,indent=2))
    rows=[]
    for wind in a.wind_speeds:
        for label,ck in loaded:
            torch.manual_seed(a.seed)
            cfg=G1WindSACEnvCfg(); cfg.scene.num_envs=a.num_envs; cfg.seed=a.seed
            # G1_DIRECTION_V1: preserve each checkpoint's native command mode.
            straight=bool(ck['training_args'].get('straight_heading', False))
            fixed_forward_command(cfg,a.command_forward_mps)
            path_mode=bool(ck['training_args'].get('path_tracking',False)) if a.path_tracking is None else a.path_tracking
            if path_mode and not straight: raise ValueError('Path tracking needs a straight-heading checkpoint')
            if a.longitudinal_feedback and not path_mode: raise ValueError('PI requires path tracking')
            if straight:
                enable_straight_heading(cfg)
                cfg.commands.base_velocity.heading_control_stiffness = a.heading_gain
            elif a.heading_gain != 1.0:
                raise ValueError('Heading gain requires straight-heading checkpoint')
            cfg.rewards.flat_orientation_l2.weight=settings['flat_orientation_weight']
            cfg.wind_enable=wind>0.; cfg.wind_model='panels'; cfg.wind_field='uniform'; cfg.wind_min_mps=wind; cfg.wind_max_mps=wind; cfg.wind_calm_probability=0.
            for key in ('wind_reference_height_m','wind_shear_exponent','wind_pressure_coefficient'): setattr(cfg,key,settings[key])
            cfg.wind_max_force_n=settings['wind_force_cap_n']
            case=out/f'{label}_wind_{wind:g}mps'; case.mkdir()
            video=a.video and abs(wind-a.video_at_wind)<1e-6
            if video: configure_video(cfg,output_dir=case/'videos',video_length=a.video_length,headless=True,filename_prefix=case.name)
            env=G1WindSACEnv(cfg)
            try:
                env.capture_eval_telemetry=True; raw,_=env.reset(); env.enable_prescribed_wind(wind,a.heading_deg,a.gust_fraction,a.gust_period_s)
                h=ObservationHistory(raw['policy'],ck['sac_cfg']['history_len']); obs=h.flattened(); dims=(obs.shape[-1],env.action_manager.total_action_dim)
                if tuple(ck['dimensions'])!=dims: raise ValueError('Checkpoint dimensions differ from environment')
                agent=SACAgent(*dims,env.device,SACConfig(**ck['sac_cfg'])); agent.load_state_dict(ck['agent']); agent.actor.eval()
                n=a.num_envs; dev=env.device
                direction=DirectionTracker(env,straight)
                if a.longitudinal_feedback:
                    enable_longitudinal_feedback(env,a.command_forward_mps,kp=a.pi_kp,
                        ki=a.pi_ki,tau=a.pi_tau,max_correction=a.pi_max_correction,
                        slew_rate=a.pi_slew_rate,settle_s=a.pi_settle_s)
                elif path_mode: enable_path_tracking(env,a.command_forward_mps)
                feedback_samples=[]
                # Store first-rollout trajectory on device, transfer once after evaluation.
                trajectory=[torch.stack((direction.origin[:,0],direction.origin[:,1],direction.latest_yaw,torch.ones(n,device=dev)),dim=-1)]
                def zeros(): return torch.zeros(n,device=dev)
                alive=torch.ones(n,dtype=torch.bool,device=dev); first_fall=torch.zeros_like(alive); ended=torch.zeros_like(alive)
                steps=zeros(); fwd=zeros(); err=zeros(); height=zeros(); lean=zeros(); reward=zeros(); force=zeros(); torso=zeros(); crossing=zeros()
                with (case/'step_metrics.csv').open('w',newline='') as f:
                    writer=csv.writer(f); writer.writerow(['step','active_first_rollouts','falls_cumulative','mean_forward_mps','velocity_rmse_mps','mean_pelvis_height_m','mean_lean_deg'])
                    for k in range(a.steps):
                        if video and camera_capture_active(k,a.video_length,0): follow_robot_camera(env)
                        with torch.inference_mode():
                            act=agent.act(obs,deterministic=True); nxt,rew,term,trunc,extra=env.step(act); falls,timeouts,done=exclusive_outcomes(term,trunc)
                            final=extra['final_obs']['policy'] if bool(done.any()) else None; _,obs=h.advance(nxt['policy'],done,final)
                            t=extra['wind_eval_telemetry']; v=t['root_lin_vel_b_mps']; z=t['root_pos_local_m'][:,2]; e=(v[:,0]-a.command_forward_mps).square()+v[:,1].square()
                            theta,world_error=direction.update(t,alive,a.command_forward_mps)
                            xy=t['root_pos_local_m'][:,:2]
                            trajectory.append(torch.stack((xy[:,0],xy[:,1],t['root_yaw_rad'],alive.float()),dim=-1))
                            crossing+= (alive & ((t['foot_separation_m']<0)|(t['knee_separation_m']<0))).float()
                            steps+=alive.float(); fwd+=torch.where(alive,v[:,0],0.); err+=torch.where(alive,e,0.); height+=torch.where(alive,z,0.); lean+=torch.where(alive,t['lean_deg'],0.)
                            shaped=shaped_reward(rew,z,env.step_dt,ck['training_args']['height_weight'],ck['training_args']['target_height'])
                            if straight: shaped=shaped-directional_penalty(theta,world_error,env.step_dt)
                            if path_mode: shaped=shaped-cross_track_penalty(direction.lateral,env.step_dt)
                            reward+=torch.where(alive,shaped,0.)
                            force+=torch.where(alive,t['wind_net_force_world_n'].norm(dim=-1),0.); torso+=torch.where(alive,t['wind_torso_world_mps'].norm(dim=-1),0.)
                            if a.longitudinal_feedback:
                                feedback_samples.append(env._path_controller.trace(alive & ~done))
                            first_fall|=alive & falls; ended|=alive & timeouts; alive &= ~done
                            denom=steps.sum().clamp_min(1); writer.writerow([k+1,int(alive.sum()),int(first_fall.sum()),float(fwd.sum()/denom),float((err.sum()/denom).sqrt()),float(height.sum()/denom),float(lean.sum()/denom)])
                reached_horizon=(steps>=a.steps)&~first_fall
                success=locomotion_success(first_fall,reached_horizon,steps,fwd,err,height,a.command_forward_mps,settings['gate_min_speed_fraction'],settings['gate_max_rmse'],settings['gate_min_height'])
                success &= crossing <= .01 * steps
                directional_success=success & direction.directional_ok(steps,a.command_forward_mps,settings['gate_min_speed_fraction'],settings['gate_max_rmse'])
                denom=steps.sum().clamp_min(1)
                result=dict(controller=label,wind_reference_mps=wind,horizon_s=a.steps*env.step_dt,initial_rollouts=n,falls=int(first_fall.sum()),survived=int(reached_horizon.sum()),early_nonfall_ends=int((ended&~reached_horizon).sum()),survival_fraction=float(reached_horizon.float().mean()),locomotion_success_fraction=float(success.float().mean()),mean_forward_mps=float(fwd.sum()/denom),velocity_tracking_rmse_mps=float((err.sum()/denom).sqrt()),mean_pelvis_height_m=float(height.sum()/denom),mean_lean_deg=float(lean.sum()/denom),mean_reward_per_step=float(reward.sum()/denom),mean_torso_wind_mps=float(torso.sum()/denom),mean_resultant_force_n=float(force.sum()/denom),crossing_step_fraction=float(crossing.sum()/denom))
                result.update(path_tracking=path_mode,straight_heading=straight,directional_success_fraction=float(directional_success.float().mean()),mean_net_forward_m=float(direction.progress.mean()),mean_abs_final_lateral_m=float(direction.lateral.abs().mean()),mean_abs_heading_error_deg=float(torch.rad2deg(direction.abs_heading_sum.sum()/denom)),world_velocity_rmse_mps=float((direction.world_error_sum.sum()/denom).sqrt()))
                if a.longitudinal_feedback:
                    with (case/'longitudinal_feedback.csv').open('w',newline='') as f:
                        w=csv.writer(f)
                        w.writerow(['env_id','step','time_s','raw_world_vx_mps','filtered_world_vx_mps',
                                    'next_reference_vx_mps','integral_mps','pi_saturated','pi_active'])
                        for k,frame in enumerate(torch.stack(feedback_samples).cpu().tolist(),1):
                            for i,values in enumerate(frame):
                                if values[-1]: w.writerow([i,k,k*env.step_dt,*values[:-1]])
                with (case/'trajectory.csv').open('w',newline='') as f:
                    w=csv.writer(f); w.writerow(['env_id','step','time_s','x_local_m','y_local_m','yaw_rad','target_yaw_rad'])
                    samples=torch.stack(trajectory).cpu().tolist(); refs=direction.reference.cpu().tolist()
                    for k,frame in enumerate(samples):
                        for i,(x,y,yaw,valid) in enumerate(frame):
                            if valid: w.writerow([i,k,k*env.step_dt,x,y,yaw,refs[i]])
                with (case/'rollouts.csv').open('w',newline='') as f:
                    writer=csv.writer(f); writer.writerow(['env_id','steps','fall','survived_horizon','locomotion_success','integrated_body_forward_m','forward_mps','rmse_mps','mean_pelvis_height_m','mean_lean_deg','directional_success','net_forward_m','final_lateral_m','mean_abs_heading_error_deg','world_velocity_rmse_mps'])
                    for i in range(n):
                        count=max(float(steps[i]),1.); writer.writerow([i,int(steps[i]),int(first_fall[i]),int(reached_horizon[i]),int(success[i]),float(fwd[i])*env.step_dt,float(fwd[i])/count,(float(err[i])/count)**.5,float(height[i])/count,float(lean[i])/count,int(directional_success[i]),float(direction.progress[i]),float(direction.lateral[i]),float(torch.rad2deg(direction.abs_heading_sum[i]/count)),float((direction.world_error_sum[i]/count).sqrt())])
                (case/'summary.json').write_text(json.dumps(result,indent=2)); rows.append(result); print('[EVAL]',result,flush=True)
            finally: env.close()
    with (out/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print('[DONE]',out,flush=True)

if __name__=='__main__': main()
