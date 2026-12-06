"""Short live Newton diagnostic: check active collision shapes/pairs and ground support."""
import argparse
from pathlib import Path
from datetime import datetime


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--steps',type=int,default=150); p.add_argument('--video',action='store_true'); a=p.parse_args()
    if a.steps<1: p.error('steps must be positive')
    import torch
    from g1_wind_sac_14.cfg import G1WindSACEnvCfg
    from g1_wind_sac_14.env import G1WindSACEnv
    from g1_wind_sac_14.leg_collision import LEG_BODIES
    from g1_wind_sac_14.recording import configure_video
    from isaaclab_newton.physics.newton_manager import NewtonManager
    cfg=G1WindSACEnvCfg(); cfg.scene.num_envs=1; cfg.wind_enable=False; cfg.wind_min_mps=cfg.wind_max_mps=0.
    out=Path(__file__).resolve().parent/'runs'/'pure_sac'/'diagnostics'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if a.video: configure_video(cfg,output_dir=out,video_length=a.steps,headless=True,filename_prefix='leg_contacts')
    env=G1WindSACEnv(cfg)
    try:
        model=NewtonManager.get_model(); labels=list(model.body_label); owners=model.shape_body.numpy(); groups=model.shape_collision_group.numpy(); filters={tuple(sorted(pair)) for pair in model.shape_collision_filter_pairs}
        # Check actual finalized model, not just the USD. Only use collidable shapes.
        import newton
        flags=model.shape_flags.numpy(); collide=int(newton.ShapeFlags.COLLIDE_SHAPES)
        shape_ids={}
        for names in LEG_BODIES.values():
            for name in names:
                bodies=[i for i,label in enumerate(labels) if label.rstrip('/').split('/')[-1]==name]
                ids=[i for i,b in enumerate(owners) if b in bodies and int(flags[i])&collide]
                if not ids: raise RuntimeError(f'No live collision shape for {name}')
                shape_ids[name]=ids; print(name,ids)
        def eligible(i,j):
            g,h=int(groups[i]),int(groups[j])
            return (tuple(sorted((i,j))) not in filters and g!=0 and h!=0
                    and ((g>0 and g==h) or (g!=h and (g<0 or h<0))))
        blocked=[]
        for l in LEG_BODIES['left']:
            for r in LEG_BODIES['right']:
                if not any(eligible(i,j) for i in shape_ids[l] for j in shape_ids[r]): blocked.append((l,r))
        if blocked: raise RuntimeError(f'Opposite-leg pairs may be filtered: {blocked}; inspect Newton groups/filters before training.')
        from itertools import combinations
        unintended=[]
        for side in LEG_BODIES.values():
            for l,r in combinations(side,2):
                if any(eligible(i,j) for i in shape_ids[l] for j in shape_ids[r]): unintended.append((l,r))
        if unintended: raise RuntimeError(f'Same-leg proxy exclusions missing: {unintended}')
        print('PASS: cross-leg collision candidates exist and same-leg proxy pairs are excluded in the finalized model.')
        env.capture_eval_telemetry=True; env.reset(); action=torch.zeros((1,14),device=env.device)
        height=[]; falls=0; foot_force_max=0.
        sensor=env.scene["contact_forces"]
        feet_ids=[sensor.body_names.index(side+"_ankle_roll_link") for side in ("left","right")]
        for k in range(a.steps):
            _,_,term,_,extra=env.step(action); t=extra['wind_eval_telemetry']; h=float(t['root_pos_local_m'][0,2]); height.append(h); falls+=int(term.sum())
            force=sensor.data.net_forces_w; force=force.torch if hasattr(force,"torch") else force
            foot_force_max=max(foot_force_max,float(force[0,feet_ids].norm(dim=-1).max()))
            if k%25==0: print(f'step={k+1} height={h:.3f} foot_sep={float(t["foot_separation_m"][0]):.3f} knee_sep={float(t["knee_separation_m"][0]):.3f}',flush=True)
        print(f'Nominal zero-action diagnostic: min_height={min(height):.3f}, falls={falls}, peak_foot_contact_force={foot_force_max:.2f} N. Zero-action standing is not a trained gait.')
        if foot_force_max<1.: raise RuntimeError('No meaningful foot contact forces observed; inspect ground and sensors.')
        print('Inspect video and contact behavior; this check does not prove mesh-level nonpenetration.')
    finally: env.close()

if __name__=='__main__': main()
