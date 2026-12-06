"""Compute every number quoted in the report from the saved experiment data -> stats.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
import pandas as pd

from circle_unitree import ARM_POSES, UnitreeG1, build_model
from wind import AIR_DENSITY, WindRamp

RUN = ROOT / "runs" / "wind_circle"
POSES = list(ARM_POSES)
SECTORS = [(-45, 45, "head"), (45, 135, "from left"), (-135, -45, "from right")]


def sector(a):
    for lo, hi, name in SECTORS:
        if lo <= a < hi:
            return name
    return "tail"


def r(x, n=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


stats = {"poses": {}}

# --- drag model check: box (inertia) vs shape (ellipsoid), robot standing, 20 m/s side wind
for name, shaped in (("box", False), ("shape", True)):
    for model in ("12dof", "29dof"):
        g1_xml = ROOT / "unitree_rl_gym" / "resources" / "robots" / "g1_description"
        spec = mujoco.MjSpec.from_file(str(g1_xml / ("scene.xml" if model == "12dof" else "g1_29dof.xml")))
        if shaped:
            from wind import enable_shape_drag
            enable_shape_drag(spec)
        m = spec.compile()
        d = mujoco.MjData(m)
        d.qpos[2] = 0.793
        w = WindRamp(m, 90, 0)
        w.set_speed(20.0)
        mujoco.mj_forward(m, d)
        F = w.part_forces(d)
        stats[f"drag20_{name}_{model}"] = dict(total=r(d.qfrc_fluid[0:3] @ w.dir, 1),
                                               parts=len(w.parts), sum_parts=r(F.sum(0) @ w.dir, 1))

g = UnitreeG1(0, 0, "29dof", "down")
w = WindRamp(g.m, 90, 0)
stats["n_bodies"] = g.m.nbody - 1
stats["n_parts"] = len(w.parts)
stats["robot_mass"] = r(g.m.body_subtreemass[1], 1)

for pose in POSES:
    d = RUN / pose
    laps = pd.read_csv(d / "laps.csv")
    smp = pd.read_csv(d / "samples.csv")
    st = pd.read_csv(d / "strides.csv")
    full = laps[laps.completed]
    last = full.iloc[-1]
    fell_lap = int(smp.lap.max()) if smp.lap.max() > laps.lap.max() else None
    fall_speed = r(smp.wind_speed.iloc[-1], 1)
    fl = smp[smp.lap == smp.lap.max()]
    onset = fl[fl.lean_deg > 20]
    onset_angle = r(onset.wind_from_deg.iloc[0], 0) if len(onset) else None
    # drag ~ k v^2 over full laps
    k = float(np.sum(full.drag_mean * full.wind_speed ** 2) / np.sum(full.wind_speed ** 4))
    ls = smp[smp.lap.isin(full.lap)]
    # group drag at the strongest full lap
    top = ls[ls.lap == last.lap]
    grp = {c: r(top[c].mean(), 1) for c in ("drag_legs", "drag_torso_head", "drag_arms")}
    # directional table for laps >= 7.5 m/s
    hi = ls[ls.wind_speed >= 7.5].copy()
    hi["sector"] = hi.wind_from_deg.apply(sector)
    sth = st[st.lap_completed & (st.wind_speed >= 7.5)].copy()
    sth["sector"] = sth.wind_from_deg.apply(sector)
    dir_tab = {}
    for sec in ("head", "from left", "from right", "tail"):
        a, b = hi[hi.sector == sec], sth[sth.sector == sec]
        dir_tab[sec] = dict(drag=r(a.drag_along_wind.mean(), 1), v_fwd=r(a.v_fwd.mean(), 2),
                            v_left=r(a.v_left.mean(), 2), lean=r(a.lean_deg.mean(), 1),
                            stride=r(b.stride_length.median(), 2), place_dw=r(100 * b.place_downwind.median(), 1),
                            clear=r(b.clearance_cm.median(), 1), hip=r(b.peak_tau_hip_roll.median(), 1),
                            n_strides=int(len(b)))
    calm_st = st[st.lap_completed & (st.wind_speed == 0)]
    top_st = st[st.lap_completed & (st.wind_speed == last.wind_speed)]
    gait = {}
    for c in ("stride_time", "duty_factor", "stride_length", "step_width", "clearance_cm", "place_downwind",
              "peak_tau_hip_roll", "peak_tau_ankle_roll", "peak_force"):
        gait[c] = dict(calm=r(calm_st[c].median(), 3), top=r(top_st[c].median(), 3))
    stf = st[st.lap_completed]
    off = {}
    for lo, hi_ in ((0, 5), (5, 7.5), (7.5, 9), (9, 12)):
        b = stf[(stf.wind_speed >= lo) & (stf.wind_speed < hi_)]
        off[f"{lo}-{hi_}"] = r(100 * (np.abs(b.stride_time - 0.8) > 0.05).mean(), 0) if len(b) else None
    total_dw = float((smp.x.iloc[-1] - smp.x.iloc[0]) * 0 + (smp.y.iloc[-1] - smp.y.iloc[0]))  # wind toward +y
    stats["poses"][pose] = dict(
        laps_full=int(len(full)), last_full=r(last.wind_speed, 1), fall_speed=fall_speed,
        fall_lap=fell_lap, fall_onset_from_deg=onset_angle,
        last_drag_min=r(last.drag_min, 1), last_drag_max=r(last.drag_max, 1), last_drag_mean=r(last.drag_mean, 1),
        last_drag_max_from=r(last.drag_max_from_deg, 0), last_lean_max=r(last.lean_max, 1),
        last_drift=r(last.center_drift_per_lap, 1), last_lap_time=r(last.lap_time, 1),
        calm_lap_time=r(full.lap_time.iloc[0], 1), k_drag=r(k, 3), CdA=r(2 * k / AIR_DENSITY, 3),
        group_drag_top=grp, directional=dir_tab, gait=gait, off_clock_pct=off,
        total_downwind_m=r(total_dw, 1), n_strides=int(len(st)), n_strides_full=int(len(stf)),
        incomplete_laps=[r(x, 1) for x in laps.wind_speed[~laps.completed]],
        drift_first_over_1m=r(full.wind_speed[full.center_drift_per_lap > 1.0].min(), 1),
        lap_time_over_15=r(full.wind_speed[full.lap_time > 15.5].min(), 1),
        max_lean_full=r(full.lean_max.max(), 1),
    )

# --- clockwise single runs (same protocol as the counter-clockwise runs above)
stats["cw"] = {}
for pose in POSES:
    d = ROOT / "runs" / "wind_circle_cw" / pose
    laps = pd.read_csv(d / "laps.csv")
    smp = pd.read_csv(d / "samples.csv")
    full = laps[laps.completed]
    fl = smp[smp.lap == smp.lap.max()]
    onset = fl[fl.lean_deg > 20]
    stats["cw"][pose] = dict(last_full=r(full.wind_speed.max(), 1), fall_speed=r(smp.wind_speed.iloc[-1], 1),
                             fall_onset_from_deg=r(onset.wind_from_deg.iloc[0], 0) if len(onset) else None,
                             incomplete_laps=[r(x, 1) for x in laps.wind_speed[~laps.completed]])

# matched-speed (7.5-9 m/s) stride by wind quarter, both turn directions
def quarter(a):
    return "head" if -45 <= a < 45 else "left" if 45 <= a < 135 else "right" if -135 <= a < -45 else "tail"


stats["turn_mirror"] = {}
for pose in POSES:
    for name, run in (("ccw", "wind_circle"), ("cw", "wind_circle_cw")):
        st = pd.read_csv(ROOT / "runs" / run / pose / "strides.csv")
        st = st[st.lap_completed & st.wind_speed.between(7.5, 9.0)]
        q = st.groupby(st.wind_from_deg.apply(quarter))
        stats["turn_mirror"][f"{pose}_{name}"] = dict(
            stride={k: r(v, 2) for k, v in q.stride_length.median().items()},
            hip={k: r(v, 1) for k, v in q.peak_tau_hip_roll.median().items()})

# --- no-training baseline suite (v4: corrected drag, training-model torque limits, model check)
SUITE = ROOT / "runs" / "suite_v4"
V3 = ROOT / "runs" / "suite_v3"                  # corrected drag, older 88 N m hip-roll limit
RAW = ROOT / "runs" / "suite_v2"                 # raw (unshielded) drag model, 88 N m hip roll
TB = SUITE / "tables"
ft = pd.read_csv(TB / "falls_table.csv")
ft["waist_deg"] = ft["waist_deg"].fillna(0)
ft["arms"] = ft["arms"].fillna("down")
ft["model"] = ft["model"].fillna("29dof")
stats["suite_falls_arms"] = json.loads(ft[(ft.kind == "circle") & (ft.model == "29dof")].to_json(orient="records"))
stats["suite_falls_variants"] = json.loads(ft[(ft.model == "12dof") | (ft.arms == "bent")].to_json(orient="records"))
ft = ft[(ft.arms == "down") & (ft.model == "29dof")]
stats["suite_falls"] = json.loads(ft.to_json(orient="records"))
ftr = pd.read_csv(RAW / "tables" / "falls_table.csv")
ftr["waist_deg"] = ftr["waist_deg"].fillna(0)
stats["suite_falls_raw"] = json.loads(ftr.to_json(orient="records"))
stats["statue"] = json.loads(pd.read_csv(SUITE / "statue.csv").to_json(orient="records"))
stats["statue_raw"] = json.loads(pd.read_csv(RAW / "statue.csv").to_json(orient="records"))
dm = json.loads((SUITE / "drag_model.json").read_text())
stats["drag_model"] = {k: dict(scale=r(v["scale"], 3), cd_target=v["cd_target"],
                               cd_raw_head=r(v["cd_raw"]["0"], 2), cd_raw_side=r(v["cd_raw"]["90"], 2),
                               cd_final_head=r(v["cd_final"]["0"], 2), cd_final_side=r(v["cd_final"]["90"], 2),
                               cd_final_min=r(min(v["cd_final"].values()), 2), cd_final_max=r(max(v["cd_final"].values()), 2),
                               cd_raw_min=r(min(v["cd_raw"].values()), 2), cd_raw_max=r(max(v["cd_raw"].values()), 2),
                               sil_head=r(v["silhouette_m2"]["0"], 3), sil_side=r(v["silhouette_m2"]["90"], 3))
                       for k, v in dm["tables"].items()}
dc = pd.read_csv(V3 / "tables" / "drag_correction.csv")
stats["drag_correction"] = dict(n=int(len(dc)), mean=r(dc.change.mean(), 1), min=r(dc.change.min(), 1),
                                max=r(dc.change.max(), 1),
                                by_kind={k: r(v, 1) for k, v in dc.groupby("kind").change.mean().items()},
                                walk_uniform_by_angle={str(int(x.angle)): r(x.change, 1) for x in dc[
                                    (dc.kind == "walk") & (dc.condition == "uniform") & (dc.waist_deg == 0)].itertuples()})
tc = pd.read_csv(TB / "torque_limit_change.csv")
stats["torque_change"] = dict(n=int(len(tc)), mean=r(tc.change.mean(), 1), min=r(tc.change.min(), 1),
                              max=r(tc.change.max(), 1), abs_mean=r(tc.change.abs().mean(), 2),
                              by_kind={k: r(v, 1) for k, v in tc.groupby("kind").change.mean().items()},
                              big=[dict(kind=x.kind, condition=x.condition, angle=None if pd.isna(x.angle) else x.angle,
                                        turn=None if pd.isna(x.turn) else x.turn, waist=x.waist_deg,
                                        v3=r(x.mean_raw, 1), v4=r(x.mean_new, 1), change=r(x.change, 1))
                                   for x in tc[tc.change.abs() >= 1.0].itertuples()])
stats["falls_v3"] = json.loads(pd.read_csv(V3 / "tables" / "falls_table.csv").to_json(orient="records"))
sat = pd.read_csv(TB / "saturation.csv")
sat["arms"] = sat["arms"].fillna("down")
stats["saturation"] = json.loads(sat[(sat.kind.isin(["walk", "stand"])) & (sat.waist_deg == 0)
                                     & (sat.condition == "uniform")].to_json(orient="records"))
summ_all = pd.read_csv(SUITE / "summary.csv")
summ_all["waist_deg"] = summ_all["waist_deg"].fillna(0)
summ_all["arms"] = summ_all["arms"].fillna("down")
summ_all["model"] = summ_all["model"].fillna("29dof")
stats["sat_overall"] = dict(
    pre_fall_hip_roll_max_pct=r(100 * summ_all[[c for c in summ_all if c.startswith("sat_pre_") and "hip_roll" in c]]
                                .max(axis=1).max(), 1),
    pre_fall_any_pct_median=r(100 * summ_all[[c for c in summ_all if c.startswith("sat_pre_")]].max(axis=1).median(), 2),
    runs_with_prefall_sat_over_1pct=int((summ_all[[c for c in summ_all if c.startswith("sat_pre_")]].max(axis=1) > 0.01).sum()))
stats["suite_seed_values_arms"] = {
    f"{p}_{'ccw' if t > 0 else 'cw'}": [r(v, 1) for v in summ_all[(summ_all.kind == 'circle') & (summ_all.turn == t)
                                                                  & (summ_all.arms == p) & (summ_all.model == "29dof")]
                                           .sort_values("seed").fall_level_speed]
    for p in ("bent", "down", "out", "up") for t in (0.5, -0.5)}
stats["suite_seed_values_12dof"] = {
    f"{'ccw' if t > 0 else 'cw'}": [r(v, 1) for v in summ_all[(summ_all.kind == 'circle') & (summ_all.turn == t)
                                                            & (summ_all.model == "12dof")].sort_values("seed").fall_level_speed]
    for t in (0.5, -0.5)}
stats["suite_runs"] = int(len(summ_all))
stats["suite_failed_runs"] = int(summ_all["error"].notna().sum()) if "error" in summ_all else 0
stats["suite_fell"] = int(summ_all.fell.sum())
stats["suite_counts"] = summ_all.kind.value_counts().to_dict()
stats["suite_strides"] = int(summ_all.strides.sum())
stats["suite_rhythm_breaks"] = int(summ_all.rhythm_breaks.sum())
summ = summ_all[(summ_all.arms == "down") & (summ_all.model == "29dof")].copy()
stats["suite_seed_values"] = {
    f"circle_{'ccw' if t > 0 else 'cw'}": [r(v, 1) for v in summ[(summ.kind == 'circle') & (summ.turn == t)]
                                           .sort_values("seed").fall_level_speed]
    for t in (0.5, -0.5)}
# fall events: mean wind when the fall started vs the level's nominal speed
ev = summ[summ.fell & summ.onset_wind_mean.notna()]
stats["onset_vs_level"] = dict(
    uniform=r((ev[ev.condition == "uniform"].onset_wind_mean - ev[ev.condition == "uniform"].fall_level_speed).median(), 2),
    gust_ref_over_mean=r((ev[ev.condition.str.contains("dryden")].onset_wind_ref
                          / ev[ev.condition.str.contains("dryden")].onset_wind_mean).median(), 2))

ftw = ft[ft.waist_deg == 0]


def _fm(kind, cond, ang):
    x = ftw[(ftw.kind == kind) & (ftw.condition == cond) & (ftw.angle == ang)]
    return float(x["mean"].iloc[0]) if len(x) else np.nan


eff = {}
for kind, angs in (("walk", [0, 45, 90, 135, 180, -135, -90, -45]), ("stand", [0, 90, 180, -90])):
    dr = [(_fm(kind, "uniform", a) - _fm(kind, "dryden", a)) for a in angs]
    lg = [(_fm(kind, "log", a) - _fm(kind, "uniform", a)) for a in angs if not (kind == "walk" and a == 45)]
    eff[kind] = dict(dryden_drop_mean=r(np.mean(dr), 1), dryden_drop_min=r(np.min(dr), 1),
                     dryden_drop_max=r(np.max(dr), 1), log_gain_mean=r(np.mean(lg), 1),
                     log_gain_min=r(np.min(lg), 1), log_gain_max=r(np.max(lg), 1))
stats["condition_effects"] = eff

lv = pd.read_csv(TB / "levels.csv")
lv["waist_deg"] = lv["waist_deg"].fillna(0)
lv = lv[(lv.arms.fillna("down") == "down") & (lv.model.fillna("29dof") == "29dof")]

# uniform / log drag ratio at the same 1 m speed (as in the analysis plot)
_u = lv[(lv.condition == "uniform") & (lv.waist_deg == 0) & lv.kind.isin(["walk", "stand"])]
_l = lv[(lv.condition == "log") & (lv.waist_deg == 0) & lv.kind.isin(["walk", "stand"])]
_ratio = (_u.groupby(["kind", "angle", "wind"]).drag.mean() / _l.groupby(["kind", "angle", "wind"]).drag.mean()).dropna()
stats["log_drag_ratio"] = r(float(_ratio[_ratio.index.get_level_values("wind") >= 2].mean()), 2)

# turning in place: drift per full turn, and lean / XCoM margin by wind angle in strong wind
tl = lv[lv.kind == "turn"]
stats["turn_drift"] = {str(w): r(tl[np.isclose(tl.wind, w)].level_drift.mean(), 1) for w in (2, 4, 6, 8, 10)}
bins = np.arange(-180, 181, 30)
cen = (bins[:-1] + bins[1:]) / 2
tv = []
for _, rr in summ[summ.kind == "turn"].iterrows():
    df = pd.read_csv(SUITE / "logs" / f"{rr['id']}.csv.gz")
    tv.append(df[(df.level > 0) & (df.wind_mean >= 0.6 * rr.fall_level_speed)][["wind_from_deg", "lean_deg", "xcom_margin"]])
tv = pd.concat(tv)
tg = tv.groupby(np.digitize(tv.wind_from_deg, bins) - 1)[["lean_deg", "xcom_margin"]].mean()
tg.index = cen[tg.index]
stats["turn_by_angle"] = dict(lean_max=r(tg.lean_deg.max(), 1), lean_max_at=r(tg.lean_deg.idxmax(), 0),
                              lean_min=r(tg.lean_deg.min(), 1), lean_min_at=r(tg.lean_deg.idxmin(), 0),
                              xcom_min=r(tg.xcom_margin.min(), 3), xcom_min_at=r(tg.xcom_margin.idxmin(), 0),
                              xcom_max=r(tg.xcom_margin.max(), 3), xcom_max_at=r(tg.xcom_margin.idxmax(), 0))

# gusts (Dryden runs; see wind_suite_analysis.gust_recovery)
gu = pd.read_csv(TB / "gusts.csv")
rec = gu.recovery_s[np.isfinite(gu.recovery_s)]
gb = gu.groupby((gu.wind // 2) * 2).fell_after.agg(["mean", "count"])
stats["gusts"] = dict(n=int(len(gu)), recovery_median=r(rec.median(), 2), recovery_q1=r(rec.quantile(0.25), 2),
                      recovery_q3=r(rec.quantile(0.75), 2), fell_pct=r(100 * gu.fell_after.mean(), 1),
                      gust_ratio_median=r(gu.gust_ratio.median(), 2),
                      by_speed=[dict(lo=int(k), hi=int(k) + 2, fell_pct=r(100 * v["mean"], 0), n=int(v["count"]))
                                for k, v in gb.iterrows() if v["count"] >= 5])

# gait while walking straight: medians by wind direction at a few speeds (uniform, no lean)
sp = []
for _, rr in summ[(summ.kind == "walk") & (summ.condition == "uniform") & (summ.waist_deg == 0)
                  & summ.angle.isin([0, 90, 180, -90])].iterrows():
    fp = SUITE / "strides" / f"{rr['id']}.csv"
    if fp.exists() and fp.stat().st_size > 5:
        d = pd.read_csv(fp)
        d["angle"] = rr.angle
        sp.append(d[d.level > 0])
sp = pd.concat(sp)
sp["wind"] = sp.wind_mean.round(1)
gw = {}
for ang, A in sp.groupby("angle"):
    gw[str(int(ang))] = {str(w): dict(stride=r(A[np.isclose(A.wind, w)].stride_length.median(), 2),
                                      clear=r(A[np.isclose(A.wind, w)].clearance_cm.median(), 1),
                                      down=r(A[np.isclose(A.wind, w)].place_downwind.median(), 2))
                         for w in (0.5, 4.0, 8.0)}
    rb = A.groupby("wind").rhythm_break.mean()
    gw[str(int(ang))]["rhythm_onset"] = r(float(rb[rb > 0.5].index.min()), 1) if (rb > 0.5).any() else None
stats["walk_gait"] = gw

marg = []
for kind in ("walk", "stand"):
    for ang in (0, 90, 180, -90):
        L = lv[(lv.kind == kind) & (lv.condition == "uniform") & (lv.angle == ang) & (lv.waist_deg == 0)]
        last = L.groupby("id").wind.max()
        pre = L[L.apply(lambda x: x.wind == last[x.id] - 0.5, axis=1)]     # level before the fatal one
        calm = L[L.wind == 0.5]
        marg.append(dict(kind=kind, angle=ang, cop_calm_cm=r(100 * calm.cop_mean.mean(), 2),
                         cop_prefall_cm=r(100 * pre.cop_mean.mean(), 2), xcom_p05_calm=r(calm.xcom_p05.mean(), 2),
                         xcom_p05_prefall=r(pre.xcom_p05.mean(), 2)))
stats["margins"] = marg

# heading hold (walk/stand): mean |heading error| in the level before the fall, and at 45 deg uniform
hd = []
for _, rr in summ[summ.kind.isin(["walk", "stand"])].iterrows():
    df = pd.read_csv(SUITE / "logs" / f"{rr['id']}.csv.gz")
    h = df[df.level > 0]
    prev = h[h.level == h.level.max() - 1]
    end = df[df.t >= df.t.iloc[-1] - 3.0]
    hd.append(dict(kind=rr.kind, condition=rr.condition, angle=rr.angle, waist=rr.waist_deg,
                   prev=prev.heading_err_deg.abs().mean(),
                   end_max=end.heading_err_deg.abs().max()))
hd = pd.DataFrame(hd)
stats["heading_prev_level_deg"] = dict(median=r(hd.prev.median(), 1), p90=r(hd.prev.quantile(0.9), 1))
stats["heading_walk_uniform_45_end_max"] = r(hd[(hd.kind == "walk") & (hd.condition == "uniform") & (hd.angle == 45)
                                               & (hd.waist == 0)].end_max.max(), 0)
stats["heading_end_max_by_case"] = {f"{k.kind}_{k.condition}_{int(k.angle)}_{int(k.waist)}": r(k.end_max, 0)
                                    for k in hd.groupby(["kind", "condition", "angle", "waist"]).end_max.max()
                                    .reset_index().itertuples()}

# drag-model diagnosis: silhouette vs summed per-part projected area vs model CdA (standing, arms down)
from PIL import Image as _PImg, ImageDraw as _PDraw


def _raster(tris, res=0.002):
    lo = tris.reshape(-1, 2).min(0) - 0.01
    hi = tris.reshape(-1, 2).max(0) + 0.01
    W, H = np.ceil((hi - lo) / res).astype(int)
    img = _PImg.new("L", (int(W), int(H)), 0)
    dr = _PDraw.Draw(img)
    for t in (tris - lo) / res:
        dr.polygon([tuple(x) for x in t], fill=1)
    return np.asarray(img, bool).sum() * res * res


g0 = UnitreeG1(0, 0, "29dof", "down")
mujoco.mj_forward(g0.m, g0.d)
diag = {}
for name, wdir in (("front", np.array([-1.0, 0, 0])), ("side", np.array([0, -1.0, 0]))):
    side = np.array([-wdir[1], wdir[0], 0.0])
    wr = WindRamp(g0.m, float(np.degrees(np.arctan2(wdir[1], wdir[0]))), 0)
    wr.set_speed(10.0)
    F = wr.part_forces(g0.d)
    q = 0.5 * AIR_DENSITY * 100
    allt, ssum, pcd = [], 0.0, []
    for (b, gid), fvec in zip(wr.parts, F):
        mid = g0.m.geom_dataid[gid]
        v0, nv = g0.m.mesh_vertadr[mid], g0.m.mesh_vertnum[mid]
        f0, nf = g0.m.mesh_faceadr[mid], g0.m.mesh_facenum[mid]
        V = g0.m.mesh_vert[v0:v0 + nv] @ g0.d.geom_xmat[gid].reshape(3, 3).T + g0.d.geom_xpos[gid]
        tris = np.c_[V @ side, V[:, 2]][g0.m.mesh_face[f0:f0 + nf]]
        a = _raster(tris)
        allt.append(tris)
        ssum += a
        pcd.append((float(fvec @ wdir) / q, a))
    sil = _raster(np.concatenate(allt))
    cda = sum(c for c, _ in pcd)
    diag[name] = dict(silhouette_m2=r(sil, 3), sum_parts_m2=r(ssum, 3), overlap=r(ssum / sil, 2),
                      model_CdA_m2=r(cda, 3), Cd_vs_silhouette=r(cda / sil, 2), Cd_vs_parts=r(cda / ssum, 2))
stats["drag_diag"] = diag

out = Path(__file__).resolve().parent / "stats.json"
out.write_text(json.dumps(stats, indent=1))
print(json.dumps(stats, indent=1))
