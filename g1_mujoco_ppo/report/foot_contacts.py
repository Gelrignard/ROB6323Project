"""Leg-leg self-contacts while walking in a steady side wind (the trip mechanism of the left-wind failure).

For each robot variant (29-joint arms down, 29-joint arms bent, 12-joint training model) and each side
(wind from the left / right), walk 20 s at 0.5 m/s holding the heading, at constant wind speeds 10-16 m/s
(corrected drag, training-model torque limits). Records the share of physics steps with any contact
between the two legs, which parts touched, and whether / when the robot fell.

    python report/foot_contacts.py            # -> report/foot_contacts.json
"""
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

VARIANTS = [("29dof", "down"), ("29dof", "bent"), ("12dof", "down")]
SPEEDS = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]


def leg_side(name):
    if name.startswith("left_") and any(k in name for k in ("hip", "knee", "ankle")):
        return "L"
    if name.startswith("right_") and any(k in name for k in ("hip", "knee", "ankle")):
        return "R"
    return None


def run(job):
    import os
    os.chdir(ROOT)
    import mujoco
    import torch
    torch.set_num_threads(1)
    from g1_wind import shield
    from g1_wind.circle_unitree import UnitreeG1
    from g1_wind.wind_field import WindField
    from wind_suite import quat_yaw, wrap, yaw_of
    model, arms, ang, W = job
    g = UnitreeG1(0.5, 0, model, arms)
    m, d = g.m, g.d
    w = WindField(m, 90.0, "uniform", shield=shield.get(arms, 0.0, model=model))
    yt = wrap(np.radians(270) - np.radians(ang))
    d.qpos[3:7] = quat_yaw(yt)
    mujoco.mj_forward(m, d)
    cs = np.array(g.cfg["cmd_scale"], dtype=np.float32)
    names = [m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    pairs, steps, touch = Counter(), 0, 0
    t_wind = 2.0 + 2.0                                  # settle 2 s, ramp 2 s, then hold 20 s
    fell_t = None
    while d.time < t_wind + 20.0:
        w.mean = 0.0 if d.time < 2.0 else min(W, (d.time - 2.0) / 2.0 * W)
        yaw = yaw_of(d.qpos[3:7])
        g.cmd = np.array([0.5, 0, np.clip(1.5 * wrap(yt - yaw), -0.8, 0.8)], np.float32) * cs
        for _ in range(g.decim):
            w.step_gusts(g.dt)
            w.apply(d)
            g.step()
            if d.time < t_wind:
                continue
            steps += 1
            hit = False
            for i in range(d.ncon):
                c = d.contact[i]
                a, b = names[c.geom1], names[c.geom2]
                sa, sb = leg_side(a), leg_side(b)
                if sa and sb and sa != sb:
                    hit = True
                    pairs[" / ".join(sorted((a.replace("_link", ""), b.replace("_link", ""))))] += 1
            touch += hit
        if g.fallen():
            fell_t = d.time - t_wind
            break
    return dict(model=model, arms=arms, wind_from=ang, wind=W, steps=steps, contact_share=touch / max(steps, 1),
                fell=fell_t is not None, fell_after_s=fell_t, pairs=dict(pairs.most_common(3)))


if __name__ == "__main__":
    jobs = [(mdl, arms, ang, W) for mdl, arms in VARIANTS for ang in (90, -90) for W in SPEEDS]
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(run, jobs))
    out = Path(__file__).resolve().parent / "foot_contacts.json"
    out.write_text(json.dumps(res, indent=1))
    for r_ in res:
        print(f"{r_['model']:6s} {r_['arms']:5s} from {r_['wind_from']:+4d} {r_['wind']:5.1f} m/s: leg contact "
              f"{100 * r_['contact_share']:5.1f}% of steps, fell {r_['fell']} {r_['fell_after_s']} {r_['pairs']}")
