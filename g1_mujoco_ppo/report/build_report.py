"""Build the PDF report from stats.json and the experiment figures."""
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUN = ROOT / "runs" / "wind_circle"
FIG = HERE / "figures"
S = json.loads((HERE / "stats.json").read_text())
P = S["poses"]
POSES = ["bent", "down", "out", "up"]
import os
OUT = Path(os.environ.get("REPORT_OUT", HERE / "G1_wind_gait_report.pdf"))

INK, INK2, MUTED, RULE, ACCENT, FILL = (colors.HexColor(c) for c in
                                        ("#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#1c5cab", "#f4f3ef"))
PAGE_W = letter[0] - 1.6 * inch

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=9.6, leading=13.4,
                      textColor=INK, spaceAfter=6, alignment=TA_LEFT)
small = ParagraphStyle("small", parent=body, fontSize=8.2, leading=10.6, textColor=INK2)
caption = ParagraphStyle("caption", parent=small, spaceBefore=3, spaceAfter=12)
h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=14, leading=18, spaceBefore=14,
                    spaceAfter=6, textColor=INK)
h2 = ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=11, leading=14, spaceBefore=10,
                    spaceAfter=4, textColor=ACCENT)
h1.keepWithNext = h2.keepWithNext = 1
title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=21, leading=26, spaceAfter=6)
subtitle = ParagraphStyle("subtitle", parent=body, fontSize=12, leading=16, textColor=INK2, spaceAfter=4)
cell = ParagraphStyle("cell", parent=body, fontSize=8.4, leading=10.4, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
code = ParagraphStyle("code", parent=body, fontName="Courier", fontSize=8.2, leading=10.6, textColor=INK,
                      backColor=FILL, borderPadding=(5, 6, 5, 6), spaceBefore=4, spaceAfter=10)

story = []
fig_n = [0]
tab_n = [0]


def para(t, st=body):
    if st in (h1, h2):
        story.append(CondPageBreak(3.0 * inch))   # don't strand a heading at the bottom of a page
    story.append(Paragraph(t, st))


def bullets(items, st=body):
    story.append(ListFlowable([ListItem(Paragraph(i, st), leftIndent=12) for i in items],
                              bulletType="bullet", start="\u2022", leftIndent=12, bulletFontSize=8,
                              spaceAfter=6))


def figure(path, cap, width=PAGE_W):
    w, h = PILImage.open(path).size
    fig_n[0] += 1
    img = Image(str(path), width=width, height=width * h / w)
    story.append(KeepTogether([img, Paragraph(f"<b>Figure {fig_n[0]}.</b> {cap}", caption)]))


def table(rows, widths, cap=None, header_rows=1, align_right_from=1):
    data = [[Paragraph(str(c), cellb if r < header_rows else cell) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=header_rows, hAlign="LEFT")
    style = [
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.8, INK2),
        ("LINEBELOW", (0, header_rows), (-1, -1), 0.3, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(style))
    block = []
    if cap:
        tab_n[0] += 1
        block.append(Paragraph(f"<b>Table {tab_n[0]}.</b> {cap}", ParagraphStyle("tc", parent=small, spaceAfter=3)))
    block.append(t)
    block.append(Spacer(1, 10))
    story.append(KeepTogether(block))


def f(x, n=1):
    return "-" if x is None else f"{x:.{n}f}"


def deg(x):
    return "-" if x is None else f"{x:+.0f}°"




# ============================================================================ data helpers
SUITE = ROOT / "runs" / "suite_v4" / "plots"
SF = S["suite_falls"]                     # 29-joint, arms down
SFV = S["suite_falls_variants"]           # 12-joint model and arms-bent cases
SFA = S["suite_falls_arms"]               # circles, all arm poses (29-joint)
SF3 = S["falls_v3"]                       # corrected drag, 88 N m hip roll
SFR = S["suite_falls_raw"]                # raw drag, 88 N m hip roll


def _find(rows, kind, cond, angle=None, turn=None, waist=0, arms=None, model=None):
    for x in rows:
        if (x["kind"] == kind and x["condition"] == cond and (angle is None or x["angle"] == angle)
                and (turn is None or x["turn"] == turn) and (x.get("waist_deg") or 0) == waist
                and (arms is None or (x.get("arms") or "down") == arms)
                and (model is None or (x.get("model") or "29dof") == model)):
            return x
    return None


def sf(kind, cond, angle=None, turn=None, waist=0):
    return _find(SF, kind, cond, angle, turn, waist)


def sfv(var, kind, cond, angle=None, turn=None):
    if var == "12dof":
        return _find(SFV, kind, cond, angle, turn, model="12dof")
    return _find(SFV, kind, cond, angle, turn, arms=var, model="29dof")


def sfa(arms, turn):
    return _find(SFA, "circle", "uniform", turn=turn, arms=arms)


def sf3(kind, cond, angle=None, turn=None, waist=0):
    return _find(SF3, kind, cond, angle, turn, waist, arms="down")


def sfr(kind, cond, angle=None, turn=None, waist=0):
    return _find(SFR, kind, cond, angle, turn, waist)


def ms(x):
    return "-" if x is None else f"{x['mean']:.1f} ± {x['sd']:.1f}"


def mn(x):
    return "-" if x is None else f"{x['mean']:.1f}"


CE, GU, TDR = S["condition_effects"], S["gusts"], S["turn_drift"]
DC, TQ = S["drag_correction"], S["torque_change"]
DM = S["drag_model"]["down_w+0"]
ST, STR = S["statue"], S["statue_raw"]
FC = json.loads((HERE / "foot_contacts.json").read_text())
lab4 = {0: "headwind", 90: "from left", 180: "tailwind", -90: "from right"}
CONDS = ("uniform", "log", "dryden", "log_dryden")
WA = [0, 45, 90, 135, 180, -135, -90, -45]
wl = {0: "ahead (0°)", 45: "front-left (+45°)", 90: "left (+90°)", 135: "rear-left (+135°)", 180: "behind (180°)",
      -135: "rear-right (-135°)", -90: "right (-90°)", -45: "front-right (-45°)"}
cnt = S["suite_counts"]


def fc_first(model, arms, side, key):
    """Lowest constant wind speed with leg-leg contact in > 1% of steps ('contact') or a fall within 20 s ('fall')."""
    rows = sorted((r_ for r_ in FC if r_["model"] == model and r_["arms"] == arms and r_["wind_from"] == side),
                  key=lambda r_: r_["wind"])
    for r_ in rows:
        if (key == "contact" and r_["contact_share"] > 0.01) or (key == "fall" and r_["fell"]):
            return f"{r_['wind']:.0f}"
    return f"> {rows[-1]['wind']:.0f}" if rows else "-"


# ============================================================================ title + summary
para("Walking in the Wind", title)
para("A no-training baseline for the Unitree G1 humanoid's pretrained walking policy in wind, simulated in MuJoCo",
     subtitle)
para("Anudamodaran Kumarakurup &nbsp;·&nbsp; November 21, 2026", ParagraphStyle("by", parent=small, spaceAfter=14))

para("Summary", h1)
para("Unitree's pretrained G1 walking policy was exposed, without any training, to horizontal wind that rose in "
     "0.5 m/s steps until the robot fell. It walked straight at fixed angles to the wind, stepped in place, turned "
     "on the spot and walked 1 m circles, in steady wind, a boundary-layer (log) profile and Dryden gusts. "
     f"{S['suite_runs']} runs with 5 seeds per case ({S['suite_strides']:,} strides) used a drag model checked "
     "against statics and a textbook drag coefficient, and Unitree's own motor torque limits. Every run ended in "
     "a fall, so every case has a measured fall speed. <b>Table 1 is the baseline a wind-trained policy has to "
     "beat</b>; every case is in <font face='Courier'>runs/suite_v4/tables/baseline.csv</font>.")
table([
    ["Case (29-joint G1, arms down)", "Steady wind (m/s)", "Dryden gusts (m/s)", "Log profile + gusts (m/s)"],
    ["Walk 0.5 m/s, headwind", ms(sf("walk", "uniform", 0)), ms(sf("walk", "dryden", 0)), ms(sf("walk", "log_dryden", 0))],
    ["Walk, wind from the left", ms(sf("walk", "uniform", 90)), ms(sf("walk", "dryden", 90)),
     ms(sf("walk", "log_dryden", 90))],
    ["Walk, wind from the right", ms(sf("walk", "uniform", -90)), ms(sf("walk", "dryden", -90)),
     ms(sf("walk", "log_dryden", -90))],
    ["Walk, tailwind", ms(sf("walk", "uniform", 180)), ms(sf("walk", "dryden", 180)), ms(sf("walk", "log_dryden", 180))],
    ["Step in place, headwind", ms(sf("stand", "uniform", 0)), ms(sf("stand", "dryden", 0)),
     ms(sf("stand", "log_dryden", 0))],
    ["Step in place, wind from the left", ms(sf("stand", "uniform", 90)), ms(sf("stand", "dryden", 90)),
     ms(sf("stand", "log_dryden", 90))],
    ["Circle 1 m, counter-clockwise / clockwise", f"{ms(sfa('down', 0.5))} / {ms(sfa('down', -0.5))}", "-", "-"],
    ["Turn in place, left / right", f"{ms(sf('turn', 'uniform', turn=0.5))} / {ms(sf('turn', 'uniform', turn=-0.5))}",
     "-", "-"],
], [2.35 * inch, 1.6 * inch, 1.45 * inch, 1.5 * inch],
    cap="No-training baseline: wind speed (at 1 m height) of the level in which the robot fell, mean ± SD over 5 "
        "seeds. 'Step in place' is the policy with a zero speed command: it cannot stand still and keeps stepping.")
bullets([
    f"<b>Gusts are the biggest hazard.</b> Dryden turbulence lowers the walking fall speed by "
    f"{f(CE['walk']['dryden_drop_min'])}-{f(CE['walk']['dryden_drop_max'])} m/s (mean {f(CE['walk']['dryden_drop_mean'])}); "
    f"the share of gusts followed by a fall rises from 0% at low wind to about {f(GU['by_speed'][-2]['fell_pct'], 0)}% at "
    f"{GU['by_speed'][-2]['lo']}-{GU['by_speed'][-2]['hi']} m/s.",
    "<b>Wind direction matters more than anything else:</b> a tailwind is easiest; headwind and front-quarter winds "
    "are hardest, apart from the left side (next point).",
    "<b>Wind from the left trips the arms-down robot over its own feet</b> (Section 2.2). The cause is the robot "
    "configuration, not the policy alone: with the arm pose the policy was trained with, or with Unitree's 12-joint "
    "training model, the left-right difference shrinks to 0.5-0.7 m/s. Unitree's motor torque limits are not the "
    "cause: the joints hardly saturate before the fatal wind level.",
    f"<b>Leaning into the wind helps:</b> a 20° forward waist lean raises the headwind fall speed by about "
    f"{f(100 * (sf('walk', 'uniform', 0, waist=20)['mean'] / sf('walk', 'uniform', 0)['mean'] - 1), 0)}% walking.",
    "<b>The extrapolated center-of-mass (XCoM) margin</b> drops steeply before most falls and is a good training "
    "signal; the center-of-pressure margin is too small to be useful.",
])
para("Ready for training", h2)
bullets([
    "<b>Baseline:</b> Table 1 and <font face='Courier'>baseline.csv</font> (fall speeds plus lean, margins, speed, "
    "heading error, drift, drag and torque saturation at 4, 8 and 12 m/s, per case).",
    "<b>Torque limits:</b> the baseline uses the same leg torque limits as MuJoCo Playground's G1 training model "
    "(hip pitch and yaw 88, hip roll and knee 139, ankles 50 N·m), and MJX enforces them exactly like MuJoCo "
    "(checked). Nothing to port.",
    "<b>Drag model:</b> ported to the GPU simulator and checked against the CPU drag (within 1.1% in force and 1.4% "
    "in overturning moment; Section 4.1).",
    "<b>Signals and curriculum:</b> XCoM margin as a reward and early-termination signal; give the policy the waist "
    "(lean); train with gusts from the middle of the curriculum on; include wind from both sides.",
    "<b>First training results</b> (Section 4, preliminary): a wind-trained policy fine-tuned from Playground's "
    "no-wind walker reaches goals without falling in calm air and at 10 m/s, but falls in 5 of 8 episodes at "
    "15 m/s. It was stopped after 20M steps.",
])

# ============================================================================ setup
story.append(PageBreak())
para("1. Setup and methods", h1)
para("1.1 Robot, policy and motor limits", h2)
para("The robot is Unitree's 29-joint G1 (<font face='Courier'>g1_29dof.xml</font> from "
     f"<font face='Courier'>unitree_rl_gym</font>; {f(S['robot_mass'])} kg), simulated in MuJoCo 4.0.1 at a 2 ms "
     "physics step. Walking comes from Unitree's pretrained policy (<font face='Courier'>motion.pt</font>), which "
     "controls the 12 leg joints at 50 Hz through PD control, with a fixed 0.8 s gait clock. It was trained on "
     "Unitree's 12-joint G1, whose torso, head and arms are fused to the pelvis. To give every part its own drag, the "
     "29-joint model is used with its 3 waist and 14 arm joints <i>locked</i> (removed and baked into the body pose) "
     "at a chosen arm pose; the leg joints get the training model's armature, damping and friction. Arms are "
     "<i>down</i> (relaxed at the sides) unless stated; Section 2.2 also uses <i>bent</i>, the pose fused into the "
     "training model, and the 12-joint training model itself.")
para("<b>Motor torque limits.</b> Unitree's files set the leg torque limits as joint actuator-force limits, which "
     "MuJoCo enforces by clamping the applied torque. They disagree on hip roll: 88 N·m in "
     "<font face='Courier'>g1_29dof.xml</font>, 139 N·m in the 12-joint training model, in "
     "<font face='Courier'>g1_29dof_rev_1_0.xml</font> and in MuJoCo Playground's G1. The baseline uses the training "
     "model's limits: hip pitch and yaw 88, hip roll 139, knee 139, ankle pitch and roll 50 N·m. The logs record both "
     "the torque the PD controller requests and the torque actually applied. (An earlier version of this report said "
     "the model had no torque limits, because it read the requested torque; the limits were enforced all along, at "
     "88 N·m for hip roll. Section 2.10 shows the effect of the change.)")
figure(FIG / "arm_poses.png", "Arm poses, left to right: <b>bent</b> (the pose fused into Unitree's 12-joint "
       "training model), <b>down</b> (the baseline), <b>out</b> and <b>up</b>.", width=PAGE_W * 0.85)

para("1.2 Drag model", h2)
para("Drag uses MuJoCo's ellipsoid fluid model on every visual mesh (36 parts on 30 bodies; air density 1.225 "
     "kg/m<super>3</super>): each part feels drag and lift from its own velocity relative to the air. Per-part forces "
     "are measured by re-evaluating each part alone in a scratch copy of the model; they add up to MuJoCo's total "
     "within 10<super>-14</super> N. On its own this model gives every part full drag even when it is hidden behind "
     f"another, so side-on, with one leg behind the other, the parts' areas add up to {f(S['drag_diag']['side']['overlap'], 1)} "
     "times the silhouette and the drag was 3.4 times too large. Two corrections fix this "
     "(<font face='Courier'>shield.py</font>):")
bullets([
    "<b>Shielding.</b> For wind from every 10° around the robot, the drag meshes are rendered from far upwind with "
    "each pixel labelled by the part it shows. A part's visible fraction is the share of its own area not hidden "
    "behind another part. At run time each part's drag coefficients are scaled by its visible fraction at the "
    "current wind angle relative to the pelvis, so the parts together see exactly the silhouette.",
    f"<b>Calibration.</b> One factor ({f(DM['scale'], 3)} for arms down) sets the whole-robot drag coefficient on the "
    f"silhouette to an average of {f(DM['cd_target'], 2)}, the middle of the 1.0-1.3 range for a blunt, human-sized "
    "body. Tables are computed in the standing posture, once per model, arm pose and waist lean.",
])
table([
    ["Wind from", "Silhouette area (m²)", "Raw model: drag at 10 m/s (N)", "Raw model: statue tips at (m/s)",
     "Corrected: drag at 10 m/s (N)", "Corrected: statue tips at (m/s)", "Corrected: hand calc. (m/s)",
     "Textbook, C<sub>d</sub> 1.0-1.3 (m/s)"],
    *[[lab4[int(x["wind_from_deg"])], f(x["silhouette_area_m2"], 3), f(xr["drag_10ms_N"]), f(xr["v_tip_sim"]),
       f(x["drag_10ms_N"]), f(x["v_tip_sim"]), f(x["v_tip_model_moment"]),
       f"{f(x['v_tip_textbook_lo'])}-{f(x['v_tip_textbook_hi'])}"] for x, xr in zip(ST, STR)],
], [0.8 * inch] + [0.76 * inch] * 7,
    cap=f"Drag check: a rigid statue of the robot ({f(ST[0]['mass'])} kg, arms down) in a slowly rising wind tips "
        "when the wind's moment about the downwind edge of its feet equals m g d. Hand calc. uses the simulator's own "
        "drag moment (checks statics); textbook uses ½ρC<sub>d</sub>A h v² on the real silhouette.")
figure(FIG / "drag_cd.png", "Whole-robot drag coefficient on the silhouette against wind angle (standing, arms "
       f"down): raw model ({f(DM['cd_raw_min'], 2)}-{f(DM['cd_raw_max'], 2)}) and corrected model "
       f"({f(DM['cd_final_min'], 2)}-{f(DM['cd_final_max'], 2)}), with the textbook range.", width=PAGE_W * 0.85)

para("1.3 Wind", h2)
bullets([
    "<b>Direction:</b> horizontal, from one fixed world direction. Reported relative to the robot's heading as where "
    "the wind comes <i>from</i>: 0° headwind, +90° from the left, -90° from the right, ±180° tailwind.",
    "<b>Uniform:</b> the same speed at every height. <b>Log profile:</b> u(z) = u<sub>ref</sub> ln(z/z<sub>0</sub>) / "
    "ln(z<sub>ref</sub>/z<sub>0</sub>), z<sub>ref</sub> = 1 m, z<sub>0</sub> = 0.03 m (open terrain); each part feels "
    "the wind at its own height, and speeds are quoted at 1 m.",
    "<b>Dryden gusts</b> (MIL-HDBK-1797, low altitude, horizontal components): along- and cross-wind shaping filters "
    "with L<sub>u</sub> = 23.1 m, L<sub>v</sub> = 11.5 m and σ = 0.196 × mean wind, advected at the mean wind speed. "
    "Checked over 20 minutes of simulated wind: σ/mean 0.18-0.20, time scale L<sub>u</sub>/V. The gust is the same "
    "for every body part.",
])

para("1.4 Protocol and measures", h2)
bullets([
    "<b>Cases:</b> <i>walk</i> straight at 0.5 m/s, a heading controller (turn command 1.5 × heading error, at most "
    "±0.8 rad/s) holding 0°, ±45°, ±90°, ±135° or 180° to the wind; <i>step in place</i> (zero speed command, heading "
    "held; the policy cannot stand still); <i>turn in place</i> at ±0.5 rad/s; <i>circles</i> of 1 m at 0.5 m/s, "
    "both directions, all four arm poses; <i>lean</i>: waist pitch locked at -10°, +10° or +20°.",
    f"<b>Wind levels:</b> from 0.5 m/s in 0.5 m/s steps (1 s ramp), each held 8 s (steady wind), 20 s (gusts) or one "
    "full turn or lap, until the robot falls (pelvis below 0.5 m). The fall onset is the first moment in the final "
    "level with lean over 20°.",
    "<b>Seeds:</b> 5 per case; a seed changes the starting leg angles (±0.02 rad), the gait-clock phase and the gust "
    "sequence. The heading controller held its heading to within a median of "
    f"{f(S['heading_prev_level_deg']['median'])}° in the level before each fall.",
    "<b>Logged:</b> 50 Hz wind, drag (total, per part, robot frame), attitude, heading, position, velocity, drift; "
    "500 Hz foot contact forces, center of pressure and its margin, center of mass, leg joint angles, requested and "
    "applied torques; every stride (timing, length, width, clearance, foot placement, rhythm breaks: strides more "
    "than 0.05 s off the 0.8 s clock); fall events.",
    "<b>Balance margins:</b> CoP margin = distance from the center of pressure to the edge of the support polygon; "
    "XCoM margin = the same for the extrapolated center of mass c + v / sqrt(g / c<sub>z</sub>) (Hof, 2005); "
    "negative means a step is needed.",
])

# ============================================================================ results
story.append(PageBreak())
para("2. Results", h1)
para("2.1 Walking straight at a fixed angle to the wind", h2)
table([
    ["Wind from", "Uniform, steady (m/s)", "Log profile, steady (m/s)", "Uniform + Dryden gusts (m/s)",
     "Log + Dryden gusts (m/s)"],
    *[[wl[a] + ("*" if a == 45 else ""), *[ms(sf("walk", c, a)) for c in CONDS]] for a in WA],
], [1.45 * inch, 1.35 * inch, 1.35 * inch, 1.4 * inch, 1.35 * inch],
    cap="Walking straight at 0.5 m/s: fall wind speed, mean ± SD over 5 seeds. *At +45° the heading controller "
        f"loses the heading before the fall (turned by up to {f(S['heading_walk_uniform_45_end_max'], 0)}°).")
bullets([
    f"<b>Direction:</b> a tailwind is easiest ({mn(sf('walk', 'uniform', 180))} m/s); rear quarters and the right side "
    f"come next; headwind ({mn(sf('walk', 'uniform', 0))}) and front quarters are harder; wind from the left is "
    f"hardest ({mn(sf('walk', 'uniform', 90))} m/s, Section 2.2).",
    f"<b>Gusts cost {f(CE['walk']['dryden_drop_min'])}-{f(CE['walk']['dryden_drop_max'])} m/s</b> at every angle; "
    f"<b>the log profile</b> adds {f(CE['walk']['log_gain_min'])}-{f(CE['walk']['log_gain_max'])} m/s (Section 2.8).",
    "<b>Spread</b> over seeds is small in steady wind (SD mostly under 0.6 m/s) and about 1 m/s with gusts.",
])
figure(SUITE / "fall_by_angle.png", "Fall wind speed against wind direction (mean ± 1 SD over 5 seeds): walking "
       "straight (left) and stepping in place (right), for each wind condition.")
WG = S["walk_gait"]
para(f"<b>Gait.</b> In calm air every stride is {f(WG['0']['0.5']['stride'], 2)} m long. A headwind shortens it "
     f"({f(WG['0']['4.0']['stride'], 2)} m at 4 m/s, {f(WG['0']['8.0']['stride'], 2)} m at 8 m/s), so forward progress "
     f"nearly stops; a tailwind lengthens it ({f(WG['180']['4.0']['stride'], 2)} and {f(WG['180']['8.0']['stride'], 2)} m). "
     "The feet land further downwind of the center of mass as the wind rises: the policy steps where it is pushed, "
     "and does not lean into the wind. Foot clearance rises and the duty factor falls before a fall, and the step "
     "rhythm breaks 0.5-2 m/s before most falls; with the wind from the left the rhythm is still intact when the "
     f"robot falls. Over the whole suite {100 * S['suite_rhythm_breaks'] / S['suite_strides']:.0f}% of strides broke "
     "rhythm.")
figure(SUITE / "gait_walk.png", "Gait against wind speed, walking with the wind from ahead, behind, the left and "
       "the right (uniform wind, 5 seeds pooled).", width=PAGE_W * 0.82)

para("2.2 The left side-wind weakness: robot model, not only the policy", h2)
para(f"With arms down the robot falls at {ms(sf('walk', 'uniform', 90))} m/s with the wind from the left but "
     f"{ms(sf('walk', 'uniform', -90))} m/s from the right, although the drag is symmetric (the statue tips at the "
     "same speed from both sides). Two checks separate the possible causes:")
bullets([
    "<b>Not a mass offset.</b> In the locked 29-joint model the center of mass is 0.1 mm from the midline and the left "
    "and right legs weigh exactly the same (10.705 kg each); the arm poses are exact mirror images. The 12-joint "
    "training model is also symmetric (0.1 mm). The two models differ front to back and in mass (35.1 against "
    "32.1 kg; center of mass 12 mm further forward in the training model).",
    "<b>Not the torque limits.</b> In the level before the fall, no leg joint reached its limit in more than "
    f"{f(S['sat_overall']['pre_fall_hip_roll_max_pct'], 1)}% of samples in any run (hip roll); the joints saturate "
    "only once the fall is under way. Raising the hip-roll limit from 88 to 139 N·m did not move the left-wind fall "
    f"({mn(sf3('walk', 'uniform', 90))} against {mn(sf('walk', 'uniform', 90))} m/s).",
    "<b>The robot trips over its own feet.</b> Walking in a steady wind from the left, the left (upwind) ankle and "
    "knee strike the right leg, and the robot falls over them; with the wind from the right, the legs do not touch "
    "until much higher speeds (Table 4).",
])
table([
    ["Robot", "Walk, from left (m/s)", "Walk, from right (m/s)", "Walk with gusts, left / right (m/s)",
     "Legs touch from (m/s), left / right wind", "Falls within 20 s from (m/s), left / right"],
    ["29-joint, arms down (baseline)", ms(sf("walk", "uniform", 90)), ms(sf("walk", "uniform", -90)),
     f"{mn(sf('walk', 'dryden', 90))} / {mn(sf('walk', 'dryden', -90))}",
     f"{fc_first('29dof', 'down', 90, 'contact')} / {fc_first('29dof', 'down', -90, 'contact')}",
     f"{fc_first('29dof', 'down', 90, 'fall')} / {fc_first('29dof', 'down', -90, 'fall')}"],
    ["29-joint, arms bent (training pose)", ms(sfv("bent", "walk", "uniform", 90)), ms(sfv("bent", "walk", "uniform", -90)),
     f"{mn(sfv('bent', 'walk', 'dryden', 90))} / {mn(sfv('bent', 'walk', 'dryden', -90))}",
     f"{fc_first('29dof', 'bent', 90, 'contact')} / {fc_first('29dof', 'bent', -90, 'contact')}",
     f"{fc_first('29dof', 'bent', 90, 'fall')} / {fc_first('29dof', 'bent', -90, 'fall')}"],
    ["12-joint training model", ms(sfv("12dof", "walk", "uniform", 90)), ms(sfv("12dof", "walk", "uniform", -90)),
     f"{mn(sfv('12dof', 'walk', 'dryden', 90))} / {mn(sfv('12dof', 'walk', 'dryden', -90))}",
     f"{fc_first('12dof', 'down', 90, 'contact')} / {fc_first('12dof', 'down', -90, 'contact')}",
     f"{fc_first('12dof', 'down', 90, 'fall')} / {fc_first('12dof', 'down', -90, 'fall')}"],
], [1.55 * inch, 0.95 * inch, 0.95 * inch, 1.1 * inch, 1.15 * inch, 1.2 * inch],
    cap="Side-wind check. Fall speeds from the suite (mean ± SD over 5 seeds). Leg contact and falls from 20 s "
        "walks in a constant wind of 10-16 m/s (1 m/s steps): the lowest speed with contact between the legs in more "
        "than 1% of physics steps, and the lowest speed at which the robot fell.")
para("So the policy has a tendency to cross its feet with the wind from the left, which shows up in both models, but "
     "how much it matters depends on the robot it drives. On the configuration it was trained for, the left-right "
     "gap is under 1 m/s (0.5-0.7); with arms down the trip happens about 6 m/s earlier. Which property of "
     "the arms-down pose causes it (mass distribution or arm drag) was not separated. A trained policy should be evaluated on both sides and with the arm configuration it will use.")
figure(SUITE / "model_check.png", "Model check: fall wind speed against wind direction for the 29-joint robot with "
       "arms down (baseline) and arms bent, and for Unitree's 12-joint training model (mean ± SD over 5 seeds).")

para("2.3 Stepping in place", h2)
table([
    ["Wind from", "Uniform, steady (m/s)", "Log profile, steady (m/s)", "Uniform + gusts (m/s)",
     "Log + gusts (m/s)", "Rigid statue tips at (m/s)"],
    *[[lab4[a], *[ms(sf("stand", c, a)) for c in CONDS],
       f([x for x in ST if int(x["wind_from_deg"]) == a][0]["v_tip_sim"])] for a in (0, 180, 90, -90)],
], [0.95 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch, 1.15 * inch],
    cap="Stepping in place (zero speed command, heading held): fall wind speed, mean ± SD over 5 seeds, against the "
        "rigid statue.")
para("The policy cannot stand still: with a zero command it keeps stepping, so most of the time it stands on one "
     "foot. That is why it does much worse than the two-footed statue in a side wind (about 15 against 25 m/s), while "
     "front and back it beats the statue by stepping forward or back to catch itself. This case measures stepping in "
     "place, not standing.")

para("2.4 Turning in place", h2)
TBA = S["turn_by_angle"]
para(f"Turning on the spot at ±0.5 rad/s, the robot fell at {ms(sf('turn', 'uniform', turn=0.5))} m/s turning left "
     f"and {ms(sf('turn', 'uniform', turn=-0.5))} m/s turning right. It cannot hold its spot: the wind blows it "
     f"{f(TDR['4'])} m per turn at 4 m/s, {f(TDR['8'])} m at 8 m/s and {f(TDR['10'])} m at 10 m/s. In strong wind it "
     f"leans most ({f(TBA['lean_max'])}°) and its XCoM margin is lowest ({f(TBA['xcom_min'], 2)} m) with the wind "
     "nearly head-on.")
figure(SUITE / "turn_in_place.png", "Turning in place, uniform wind, 5 seeds per direction: drift per full turn "
       "(left); lean (middle) and XCoM margin (right) against the wind's angle to the heading in strong wind.")

para("2.5 Circles: turn direction and arm pose", h2)
SVA = S["suite_seed_values_arms"]
table([
    ["Arm pose", "Counter-clockwise, seeds 0-4 (m/s)", "Mean ± SD", "Clockwise, seeds 0-4 (m/s)", "Mean ± SD"],
    *[[p, ", ".join(f(v) for v in SVA[f"{p}_ccw"]), ms(sfa(p, 0.5)), ", ".join(f(v) for v in SVA[f"{p}_cw"]),
       ms(sfa(p, -0.5))] for p in POSES],
    ["12-joint model", ", ".join(f(v) for v in S["suite_seed_values_12dof"]["ccw"]), ms(sfv("12dof", "circle", "uniform", turn=0.5)),
     ", ".join(f(v) for v in S["suite_seed_values_12dof"]["cw"]), ms(sfv("12dof", "circle", "uniform", turn=-0.5))],
], [1.0 * inch, 1.85 * inch, 0.95 * inch, 1.85 * inch, 0.95 * inch],
    cap="Circles (1 m), uniform wind, 5 seeds per turn direction.")
para("Falls on circles start with the wind from the outside of the turn "
     f"(arms down: median {deg(sfa('down', 0.5)['onset_from'])} counter-clockwise, {deg(sfa('down', -0.5)['onset_from'])} "
     "clockwise), where it adds to the inward lean of the turn. On clockwise circles the outside is the left, so the "
     "left side-wind trip makes clockwise circles the weak direction with arms down.")
figure(SUITE / "circles_arms.png", "Circles by arm pose: fall wind speed for each seed, both directions, with "
       "mean ± SD.", width=PAGE_W * 0.85)

para("2.6 Leaning the torso", h2)
LD = [-10, 0, 10, 20]
lf = {0: "facing into the wind", 180: "back to the wind", 90: "wind from the left"}
table([
    ["Case", "Wind", "Waist -10° (back)", "0°", "+10°", "+20° (forward)"],
    *[[("step in place" if k == "stand" else "walk"), lf[a], *[ms(sf(k, "uniform", a, waist=w)) for w in LD]]
      for k in ("stand", "walk") for a in (0, 180, 90)],
], [0.95 * inch, 1.45 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch],
    cap="Fall wind speed (m/s, mean ± SD over 5 seeds) with the waist pitch locked at four angles; uniform wind.")
para(f"Facing the wind, a 20° forward lean raises the fall speed from {mn(sf('walk', 'uniform', 0))} to "
     f"{mn(sf('walk', 'uniform', 0, waist=20))} m/s walking and from {mn(sf('stand', 'uniform', 0))} to "
     f"{mn(sf('stand', 'uniform', 0, waist=20))} m/s stepping in place: the forward-shifted weight balances the wind's "
     "moment. Leaning with the wind costs about as much. The policy cannot lean today (the waist is locked and it "
     "never saw a lean in training), so giving a trained policy the waist is a direct way to gain wind tolerance.")
figure(SUITE / "lean.png", "Fall wind speed against locked waist pitch, stepping in place (left) and walking "
       "(right), for three wind directions (mean ± SD over 5 seeds).", width=PAGE_W * 0.9)

para("2.7 Gusts", h2)
OV = S["onset_vs_level"]
para(f"Dryden gusts lower the fall speed at every angle, by {f(CE['walk']['dryden_drop_mean'])} m/s on average "
     f"walking and {f(CE['stand']['dryden_drop_mean'])} m/s stepping in place, and falls are triggered by gusts: at "
     f"fall onset the instantaneous wind was a median {f(OV['gust_ref_over_mean'], 2)} times the mean. Of "
     f"{GU['n']:,} gusts (along-wind peaks more than 1σ above the mean, at least 2 s apart), the robot recovered from "
     f"most in a median {f(GU['recovery_median'])} s (lean back within 25% of its disturbance; middle half "
     f"{f(GU['recovery_q1'])}-{f(GU['recovery_q3'])} s); {f(GU['fell_pct'])}% were followed by a fall within 6 s.")
table([
    ["Mean wind (m/s)", *[f"{b['lo']}-{b['hi']}" for b in GU["by_speed"]]],
    ["Gusts", *[f"{b['n']:,}" for b in GU["by_speed"]]],
    ["Followed by a fall", *[f"{f(b['fell_pct'], 0)}%" for b in GU["by_speed"]]],
], [1.25 * inch] + [(PAGE_W - 1.25 * inch) / len(GU["by_speed"])] * len(GU["by_speed"]),
    cap="Gusts followed by a fall within 6 s, by mean wind speed (all Dryden runs, arms down).")
figure(SUITE / "gusts.png", "Share of runs still up against mean wind speed, steady wind against gusts, walking "
       "(left) and stepping in place (middle); recovery time after a gust (right).")

para("2.8 Log wind profile", h2)
para(f"At the same speed at 1 m, a uniform wind pushes {f(S['log_drag_ratio'], 2)} times as hard as the log profile, "
     f"which is slower near the ground. The fall speed rises by {f(CE['walk']['log_gain_mean'])} m/s on average "
     f"walking ({f(CE['walk']['log_gain_min'])}-{f(CE['walk']['log_gain_max'])}): most angles gain little, because "
     "the legs carry much of the drag but little of the tipping moment, while wind from the left gains most (3.3-3.5 m/s steady), "
     "consistent with wind on the legs driving the left-wind trip.")

para("2.9 Balance margins", h2)
MG = S["margins"]
table([
    ["Case", "Wind from", "CoP margin, calm (cm)", "CoP margin, level before fall (cm)",
     "XCoM margin 5th pct., calm (m)", "XCoM margin 5th pct., level before fall (m)"],
    *[[("step in place" if x["kind"] == "stand" else "walk"), lab4[x["angle"]], f(x["cop_calm_cm"], 2),
       f(x["cop_prefall_cm"], 2), f(x["xcom_p05_calm"], 2), f(x["xcom_p05_prefall"], 2)] for x in MG],
], [0.9 * inch, 0.85 * inch, 1.0 * inch, 1.25 * inch, 1.2 * inch, 1.3 * inch],
    cap="Balance margins in calm air and in the last wind level before the fall (uniform wind, mean over seeds).")
para("The CoP margin is about 1.5 cm in calm air (mostly one foot on the ground) and a weak warning. The XCoM "
     "margin (5th percentile per level) sits near -0.1 m in calm air and falls steeply in the 1-2 m/s before most "
     "falls: a good reward or early-termination signal. The exception is the left side-wind trip, which comes with "
     "little warning.")
figure(SUITE / "margins_vs_wind.png", "Balance margins against wind speed for four wind directions (uniform wind, "
       "mean ± 1 SD over seeds): walking (left) and stepping in place (right).", width=PAGE_W * 0.9)

para("2.10 Sensitivity to the modelling choices", h2)
para(f"<b>Drag correction.</b> Across {DC['n']} cases run with both drag models (88 N·m hip roll), correcting the drag "
     f"raised the fall speed by {f(DC['mean'])} m/s on average ({f(DC['min'])} to {f(DC['max'])}). All qualitative "
     "conclusions held; the left-right asymmetry became clearer because the over-estimated side drag had felled the "
     "robot from either side.")
para(f"<b>Torque limits.</b> Raising the hip-roll limit from 88 to 139 N·m (corrected drag, arms down, {TQ['n']} "
     f"cases) changed the fall speed by {f(TQ['mean'])} m/s on average (mean absolute change {f(TQ['abs_mean'], 2)} "
     f"m/s; range {f(TQ['min'])} to {f(TQ['max'])}). The limits are rarely reached before a fall, so the baseline is "
     "not sensitive to them.")
figure(SUITE / "torque_limit_change.png", "Fall speed per case with the 139 N·m hip-roll limit (baseline) against "
       "88 N·m (mean ± SD over 5 seeds).", width=PAGE_W * 0.6)

# ============================================================================ baseline / training
para("3. Using the baseline for training", h1)
bullets([
    "<b>Compare like with like.</b> Run a trained policy through the same protocol (wind levels, hold times, seeds, "
    "drag model, torque limits; <font face='Courier'>wind_suite.py</font>) and compare row by row with "
    "<font face='Courier'>runs/suite_v4/tables/baseline.csv</font>. Report both wind sides and the gust cases.",
    "<b>Port the drag model to Playground</b> (done; Section 4.1). The shielding tables "
    "(<font face='Courier'>runs/shield/*.npz</font>) are applied per part in JAX. Playground's G1 holds its arms in "
    "the baseline's arms-down pose, so the arms-down table applies.",
    "<b>Torque limits:</b> already identical in Playground's G1 and enforced by MJX.",
    "<b>Reward and termination:</b> the XCoM margin; lean as a capability (waist pitch); gusts from the middle of the "
    "curriculum on; wind from all directions, both sides.",
])


# ============================================================================ training (first results)
T = json.loads((HERE / "training_stats.json").read_text())
TP, TR, TD = T["play"], T["runs"], T["drag"]
story.append(PageBreak())
para("4. First training results (stopped early)", h1)
para("A first wind-trained policy was trained on the GPU and stopped after a short run, so these results are "
     "preliminary. They have not yet been run through the baseline suite, so they cannot yet be compared with "
     "Table 1 row by row.")
para("4.1 The wind model on the GPU", h2)
para("Training uses MuJoCo Playground's G1 (29 joints, same leg torque limits as the baseline) in MJX on an RTX 3080. "
     "MJX has only MuJoCo's simpler inertia-box fluid model, so MuJoCo's ellipsoid fluid model was ported to JAX "
     "term by term (<font face='Courier'>rl/wind_mjx.py</font>). It covers drag, Kutta lift, Magnus force, added mass "
     "and viscous terms. It uses the baseline's 36 drag parts, the shielding by wind angle, the calibration factor, "
     "the log profile and Dryden gusts, and it is evaluated at every 2 ms physics step and applied as per-body "
     "external forces.")
table([
    ["Check (192 cases: 4 poses x 6 wind angles x 4 speeds of 3-35 m/s x 2 profiles)", "Median error", "Worst error"],
    ["Same robot pose, JAX port against MuJoCo's C code: total force", "-",
     f"{100 * TD['check1_force_rel_err_max']:.4f}%"],
    ["Playground G1 against the baseline robot: total force", f"{100 * TD['check2_force_rel_err_median']:.2f}%",
     f"{100 * TD['check2_force_rel_err_max']:.1f}%"],
    ["Playground G1 against the baseline robot: overturning moment about the ground",
     f"{100 * TD['check2_ground_moment_rel_err_median']:.2f}%", f"{100 * TD['check2_ground_moment_rel_err_max']:.1f}%"],
], [4.4 * inch, 1.2 * inch, 1.2 * inch],
    cap="Drag port check against the CPU baseline's drag model (target: within 5%). Dryden gusts in JAX: standard "
        "deviation 0.20-0.21 of the mean wind (target 0.196).")
para("4.2 Training setup", h2)
bullets([
    "<b>Task:</b> walk to a goal 10-30 m away in a random direction and stop within 0.3 m of it, without falling, "
    "within 60 s.",
    "<b>Learning:</b> PPO with separate actor and critic inputs, 4,096 parallel simulations, 23,000 steps per "
    "second.",
    "<b>Critic inputs:</b> what the actor sees, a 50-step history, the goal, true velocities, joint torques, foot "
    "contacts, the wind vector, the drag force and the XCoM margin.",
    "<b>Actions:</b> the 12 leg joints plus waist roll and pitch. Waist yaw and the arms are held in the baseline's "
    "arms-down pose, so the drag tables still apply.",
    "<b>Rewards:</b> progress toward the goal, a reach bonus, a fall penalty, the XCoM margin, upright posture with "
    "lean allowed in proportion to the wind, foot air time and gait phase, and penalties on action rate, torque and "
    "foot slip. From v2 on, the goal is also turned into a walking command (forward speed plus a turn rate toward "
    "the goal) and its tracking is rewarded.",
    "<b>Curriculum:</b> each simulation's mean wind is drawn from 0 up to its own level. The level starts at 5 m/s "
    "and rises 2.5 m/s once more than 80% of goals are reached. Gusts are added from 12.5 m/s. 20% of episodes are "
    "calm. Winds from the side and rear, mostly from the left, are drawn more often.",
    "<b>Domain randomization:</b> ground friction, link masses, motor strength ±15%, drag coefficient ±30%, sensor "
    "noise, and 0 or 20 ms action delay.",
])
para("4.3 Runs", h2)
table([
    ["Run", "What changed", "Steps", "Goals reached", "Episodes ending in a fall", "Time up (s)",
     "Distance left (m)"],
    *[[TR[k]["label"].split(":")[0], why, f"{TR[k]['steps_m']}M", f"{100 * TR[k]['success']:.0f}%",
       f"{100 * TR[k]['fall']:.0f}%", f"{TR[k]['len_s']:.0f}", f"{TR[k]['dist_left']:.0f}"]
      for k, why in (("stage1_200M", "learning from scratch; actor sees a 50-step history and the goal"),
                     ("stage1_v2_track", "goal turned into a walking command; tracking reward; velocity estimate"),
                     ("stage1_v3_walkcmd", "always walk forward while turning (continued from v2)"),
                     ("stage1_v4_warm", "actor initialized from the no-wind walking policy; critic new"))],
], [0.45 * inch, 2.45 * inch, 0.55 * inch, 0.75 * inch, 0.95 * inch, 0.75 * inch, 0.9 * inch],
    cap="Training runs, evaluated in a steady 15 m/s wind (256 episodes, 60 s, goal about 19 m away at the start). "
        "Each run was stopped at the evaluation shown.")
bullets([
    "<b>v1-v3 never walked to a goal.</b> v1 learned to step in place. v2 learned to stand still: its command asked "
    "for zero forward speed whenever the goal was to the side, so a robot that never turned was rewarded for "
    "standing. v3 stayed up longer but stepped less and less.",
    "<b>v4 starts from a policy that already walks.</b> The no-wind G1 policy (100M steps, about 2.7 touchdowns per "
    "second) was reused as the actor, with the goal given as the walking command it already understands. After 20M "
    "steps it reached 16% of goals at 15 m/s, against 0% for every earlier run.",
    "<b>Departure from the plan:</b> the v4 actor has no 50-step history, because it keeps the no-wind policy's 103 "
    "inputs. Only the critic has the history.",
])
figure(FIG / "training_curves.png", "Evaluation at a steady 15 m/s after each stretch of training. v3 continued "
       "from v2 (so it starts at v2's 40M-step level); v4 started from the no-wind walking policy. The same numbers "
       "are in Table " + str(tab_n[0]) + ".")
para("4.4 The best policy so far (v4 after 20M steps)", h2)
rows = [["Mean wind (m/s)", "Reached the goal", "Fell", "Still walking at 40 s", "Distance closed (m)",
         "Touchdowns per second", "Contact or swing phases under 60 ms"]]
for lv in ("0", "10", "15"):
    x = TP[lv]
    rows.append([lv, f"{x['reached']}/{x['n']}", f"{x['fell']}/{x['n']}", f"{x['running']}/{x['n']}",
                 f"{x['closed_min']:.0f}-{x['closed_max']:.0f}", f"{x['td_min']:.1f}-{x['td_max']:.1f}",
                 f"{100 * x['short_min']:.0f}-{100 * x['short_max']:.0f}%"])
table(rows, [0.8 * inch, 0.8 * inch, 0.6 * inch, 0.95 * inch, 1.0 * inch, 1.0 * inch, 1.5 * inch],
      cap="Best checkpoint so far, 8 episodes of 40 s at each steady wind speed (no gusts), the same 8 goals at "
          "each speed. Touchdowns count only contacts lasting 60 ms or more.")
bullets([
    f"<b>Calm and 10 m/s: no falls.</b> In 40 s it reached "
    f"{TP['0']['reached']} of 8 goals in calm air and {TP['10']['reached']} of 8 at 10 m/s. Several other episodes "
    f"ended a few tenths of a metre from the goal, circling it rather than stopping inside 0.3 m.",
    f"<b>15 m/s:</b> {TP['15']['fell']} of 8 episodes fell, at "
    + ", ".join(f"{s:.0f}" for s in TP['15']['fell_after']) + " s, and none reached the goal.",
    "<b>Gait:</b> about 2.5-3.3 real touchdowns per second, close to the 2.5 target. But 10-39% of contact or "
    "swing phases last under 60 ms, so the feet tap rather than step cleanly.",
])
figure(FIG / "v4_frames.png", "The best policy at 10 m/s: frames at 0, 6, 12 and 18 s. Green disc: start; red "
       "pole: goal; blue arrow: wind. Videos at 0, 10 and 15 m/s: <font face='Courier'>runs_rl_videos/"
       "20261121-141429-stage1_v4_warm/</font>.")
para("4.5 What is still needed", h2)
bullets([
    "<b>Longer training.</b> v4 was stopped after 20M steps. The wind curriculum never left its first level "
    "(0-5 m/s), so gusts and hurricane-level winds (about 20 m/s at 1 m height) were not trained.",
    "<b>Reaching the goal.</b> Slow down near the goal, so the robot stops inside 0.3 m instead of circling it.",
    "<b>Foot chatter.</b> Penalize short contacts or add a minimum-swing-time term.",
    "<b>Actor history.</b> Train a 50-step-history actor that copies v4's behaviour, as specified.",
    "<b>Comparison with the baseline.</b> Run the trained policy through the CPU suite with a matching robot "
    "(Playground's G1 with arms held down and waist roll/pitch actuated), and compare it with Table 1 row by row.",
])

# ============================================================================ limitations
para("5. Limitations", h1)
bullets([
    "<b>Baseline without training:</b> Sections 1-3 describe the pretrained policy's passive tolerance. The trained "
    "policy in Section 4 is preliminary and runs on Playground's G1, not the baseline robot.",
    "<b>Drag while leaning:</b> the drag shielding assumes an upright waist, so it is approximate when the trained "
    "policy leans the waist.",
    "<b>Model mismatch:</b> the policy was trained on the 12-joint model; the baseline robot is the 29-joint model "
    "with a locked upper body (3 kg heavier, center of mass 12 mm further back). Section 2.2 shows this matters for "
    "side winds from the left.",
    "<b>Drag:</b> shielding is computed in the standing posture (leg motion is ignored), the overall level is "
    "calibrated to C<sub>d</sub> 1.15 rather than measured (real fall speeds could differ by roughly ±10%), and parts "
    "are fitted ellipsoids.",
    "<b>Wind:</b> gusts are horizontal and the same for every body part; no vortex shedding or ground effect.",
    "<b>Motors:</b> torque limits only; no speed-dependent torque, motor heating or latency.",
    "<b>Heading control:</b> a proportional loop on the turn command; at +45° it loses the heading before the fall.",
    "<b>Contacts:</b> MuJoCo's default ground friction and contact settings.",
])

# ============================================================================ reproducing
para("6. Reproducing the results and data", h1)
para("Everything is in <font face='Courier'>C:\\Users\\Owner\\Humanoidinwind</font> (Python 3.12, "
     "<font face='Courier'>.venv</font>).")
story.append(Paragraph(
    "python shield.py --arms down bent out up &nbsp;# drag tables (also built automatically)<br/>"
    "python wind_suite.py --workers 14 --out runs/suite_v4 &nbsp;# ~1.6 h on 14 cores<br/>"
    "python wind_suite_analysis.py &nbsp;# runs/suite_v4, compared with runs/suite_v3<br/>"
    "python report/foot_contacts.py<br/>"
    "python report/render_figures.py &amp;&amp; python report/drag_figure.py &amp;&amp; python report/compute_stats.py "
    "&amp;&amp; python report/build_report.py",
    code))
table([
    ["File", "Contents"],
    ["circle_unitree.py", "G1 model (29-joint locked upper body or 12-joint), arm poses, torque limits "
                          "(TORQUE_LIMITS), Unitree's policy."],
    ["wind_field.py", "Wind field (uniform, log profile, Dryden gusts), per-part drag, shielding at run time, CoP and "
                      "XCoM margins."],
    ["shield.py, runs/shield/", "Drag shielding and calibration tables, one per model, arm pose and waist lean."],
    ["wind_suite.py", "The suite: every case, seed and wind condition; statue check; logging."],
    ["wind_suite_analysis.py", "Tables and plots for a suite folder."],
    ["runs/suite_v4/", "The baseline. logs/ (50 Hz), hf/ (500 Hz: contacts, CoP, COM, joints, requested and applied "
                       "torques), parts/ (per-part drag), strides/, summary.csv (one row per run incl. fall events and "
                       "torque saturation), statue.csv, drag_model.json, plots/, tables/ (baseline.csv, falls_table.csv, "
                       "levels.csv, gusts.csv, saturation.csv, model_check.csv, torque_limit_change.csv)."],
    ["runs/suite_v3/, runs/suite_v2/", "The same suite with the 88 N·m hip-roll limit, with corrected (v3) and raw "
                                       "(v2) drag; for the sensitivity checks."],
    ["runs/wind_circle*/", "The earlier circle study (Appendix A)."],
    ["report/foot_contacts.json", "Leg-leg contacts in steady side wind (Table 4)."],
    ["report/stats.json", "Every number quoted in this report."],
    ["rl/", "Training (WSL, venv ~/rl): wind_mjx.py (drag in JAX), verify_drag.py, g1_wind_goal.py (task), "
            "train_wind.py, play.py (gait check and video), diagnose.py."],
    ["runs_rl_results/", "Training runs: logs, settings, checkpoints, eval_summary.csv, README.md. Best: "
                         "20261121-141429-stage1_v4_warm/checkpoints/000020070400."],
    ["report/training_stats.json", "Numbers quoted in Section 4 (report/training_figures.py)."],
], [1.9 * inch, PAGE_W - 1.9 * inch], cap="Code and data.")

# ============================================================================ appendix A: earlier circle study
story.append(PageBreak())
para("Appendix A: earlier circle study (raw drag model)", h1)
para("Before the suite, single runs walked 1 m circles (0.5 m/s, 0.5 rad/s) with one full lap per wind speed, for "
     "four arm poses and both turn directions. They used the raw drag model (about 1.7 times too much drag head-on, "
     "3.4 times side-on) and one seed each, so their <b>wind speeds are superseded</b> by Section 2.5. Their "
     "qualitative findings about the gait still hold and are confirmed by the suite:")
bullets([
    f"<b>Direction dominates the gait.</b> At 7.5 m/s and above (arms down) a headwind cut the stride to "
    f"{f(P['down']['directional']['head']['stride'], 2)} m and stalled forward progress; a tailwind lengthened it to "
    f"{f(P['down']['directional']['tail']['stride'], 2)} m (calm {f(P['down']['gait']['stride_length']['calm'], 2)} m).",
    "<b>The policy steps where it is pushed.</b> Feet landed 6-9 cm downwind of the center of mass; it did not lean "
    "into the wind or widen its stance.",
    "<b>It cannot hold its course.</b> The circle drifted downwind by more than 1 m per lap from 4-4.5 m/s and by "
    "9-16 m per lap near failure.",
    "<b>Failure follows a breakdown of the step rhythm;</b> strides stayed on the 0.8 s clock until shortly before "
    "the fall.",
    "<b>Single runs vary by up to ±2 m/s;</b> this is why the suite uses 5 seeds.",
])
table([
    ["Arm pose", "Fell at, ccw (m/s)", "Fell at, cw (m/s)", "Fall onset wind from, ccw", "Fall onset wind from, cw",
     "Suite (corrected), ccw / cw (m/s)"],
    *[[p, f(P[p]["fall_speed"]), f(S["cw"][p]["fall_speed"]), deg(P[p]["fall_onset_from_deg"]),
       deg(S["cw"][p]["fall_onset_from_deg"]), f"{mn(sfa(p, 0.5))} / {mn(sfa(p, -0.5))}"] for p in POSES],
], [0.75 * inch, 1.0 * inch, 1.0 * inch, 1.3 * inch, 1.3 * inch, 1.55 * inch],
    cap="Earlier single circle runs (raw drag) against the suite's seeded means (corrected drag, training torque limits).")
figure(RUN / "down" / "by_wind_angle.png", "Earlier study, arms down, raw drag: drag, lean, forward speed and "
       "sideways drift against the wind's direction; one line per lap, coloured by wind speed.")
figure(RUN / "down" / "gait_by_wind_angle.png", "Earlier study, arms down, raw drag: gait measures against wind "
       "direction, laps pooled into wind-speed bands.")

# ============================================================================ appendix B: project reference
story.append(PageBreak())
para("Appendix B: project reference", h1)
para("Environment", h2)
bullets([
    "Windows 11, 16 logical cores, CPU simulation; Python 3.12 <font face='Courier'>.venv</font>; MuJoCo 4.0.1, "
    "PyTorch 2.15 (CPU), pandas, matplotlib, reportlab, pypdfium2.",
    "GPU training (WSL Ubuntu-22.04): <font face='Courier'>~/rl</font> (Python 3.10, JAX 0.6.2, RTX 3080), MuJoCo "
    "Playground v0.1.0 at <font face='Courier'>~/mujoco_playground</font> with MuJoCo/MJX 3.4.0; G1 environments "
    "G1JoystickFlatTerrain / RoughTerrain; about 5,500 environment steps/s at 8,192 environments.",
    "Robot models: <font face='Courier'>unitree_rl_gym/resources/robots/g1_description/g1_29dof.xml</font> (baseline) "
    "and <font face='Courier'>g1_12dof.xml</font> (training model); policy "
    "<font face='Courier'>unitree_rl_gym/deploy/pre_train/g1/motion.pt</font>; config "
    "<font face='Courier'>deploy/deploy_mujoco/configs/g1.yaml</font>.",
])
para("Conventions and parameters", h2)
bullets([
    "Wind blows toward world +y. Wind-from angle relative to heading: 0° head, +90° left, -90° right, ±180° tail. "
    "Turn +0.5 rad/s = counter-clockwise.",
    "Fall: pelvis below 0.5 m. Fall onset: first lean over 20° in the final level. Foot contact: normal force over "
    "15 N, 20 ms debounce. Log-profile speeds at 1 m.",
    "Physics 2 ms; policy 50 Hz; gait clock 0.8 s; action scale 0.25 rad about default leg angles [-0.1, 0, 0, 0.3, "
    "-0.2, 0]; PD kp [100, 100, 100, 150, 40, 40], kd [2, 2, 2, 4, 2, 2]; leg armature 0.01, damping 0.001, friction "
    "loss 0.1. Observation (47): angular velocity × 0.25, gravity direction, command × [2, 2, 0.25], joint offsets, "
    "joint velocities × 0.05, previous action, sin/cos of the clock.",
    "Arm poses (left arm shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw; right mirrored): down [0.2, 0.2, "
    "0, 1.28, 0, 0, 0], bent all 0, out [0, 1.5, 0, 1.28, 0, 0, 0], up [-2.8, 0.2, 0, 1.28, 0, 0, 0].",
    "Drag: WindField(shield=shield.get(arms, waist_deg, model=...)) scales geom_fluid entries 1-5 of each part by "
    "calibration × visible fraction at the wind angle relative to the pelvis yaw, before every physics step. "
    "wind.WindRamp (viewer, Appendix A) still uses the raw model.",
    "Torque limits: build_model(torque='training') sets the leg joints' actuator-force ranges; "
    "UnitreeG1.applied_torque() and requested_torque() give both values.",
])
para("Known issues and history", h2)
bullets([
    "The raw drag model over-estimated the wind force; corrected in runs/suite_v3 onward.",
    "The torque limits were always enforced; an earlier report misread the requested torque as applied. The "
    "29-joint file's 88 N·m hip-roll limit was replaced by the training model's 139 N·m in runs/suite_v4.",
    "Our own PPO policy (g1_env.py, train.py) learned to shuffle its feet (about 11 touchdowns per second) and was "
    "abandoned for Unitree's pretrained policy.",
    "The policy cannot stand still; the rigid statue is used for the tipping check.",
    "PowerShell mangles quotes in inline <font face='Courier'>python -c</font> commands; put scripts in files.",
])


def on_page(c, doc):
    c.saveState()
    c.setFont("Helvetica", 7.5)
    c.setFillColor(MUTED)
    c.drawString(0.8 * inch, 0.5 * inch, "Walking in the Wind - Unitree G1 in MuJoCo")
    c.drawRightString(letter[0] - 0.8 * inch, 0.5 * inch, f"{doc.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                        topMargin=0.75 * inch, bottomMargin=0.8 * inch, title="Walking in the Wind",
                        author="Anudamodaran Kumarakurup",
                        subject="Effect of steady horizontal wind on the Unitree G1's learned gait (MuJoCo)")
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
