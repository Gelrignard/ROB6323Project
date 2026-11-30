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


# ============================================================================ title + summary
para("Walking in the Wind", title)
para("How wind affects the Unitree G1 humanoid's learned walking gait: a MuJoCo simulation study, "
     "with a pre-training experiment suite and project reference", subtitle)
para("Anudamodaran Kumarakurup &nbsp;·&nbsp; November 20, 2026", ParagraphStyle("by", parent=small, spaceAfter=14))

para("Summary", h1)
para("A simulated Unitree G1 humanoid, driven by Unitree's pretrained walking policy, walked 1 m circles in a "
     "steady wind that blew horizontally from one fixed direction. Each lap was one full 360° turn at a constant "
     "wind speed; the wind was raised by 0.5 m/s between laps until the robot fell. Because the robot turns "
     "through every heading on every lap, the data separate the effect of <i>how strong</i> the wind is from "
     "<i>where it hits the robot</i>. Aerodynamic drag was computed on every body part from its actual shape and "
     "verified to add up to the simulator's total. The experiment was repeated with four arm poses "
     f"({sum(P[p]['n_strides'] for p in POSES):,} strides analysed in total). The policy was used as-is; "
     "it was never trained with wind.")
bullets([
    f"<b>The robot walks full circles up to {f(P['up']['last_full'])}-{f(P['bent']['last_full'])} m/s</b> "
    f"(a fresh breeze) and falls at {f(P['up']['fall_speed'])}-{f(P['bent']['fall_speed'])} m/s, depending on "
    "arm pose. Arms raised overhead fail first; arms bent forward last longest.",
    f"<b>Drag grows with the square of wind speed and hardly depends on direction or arm pose.</b> All four poses "
    f"have an effective drag area of {f(P['down']['CdA'], 2)} m<super>2</super> (C<sub>d</sub>A). In the "
    "strongest full lap, drag stays within about 15% of its lap mean all the way around the circle.",
    "<b>Wind direction, not speed, dominates how the robot walks.</b> At 7.5 m/s and above, a headwind cuts "
    f"stride length to {f(P['down']['directional']['head']['stride'], 2)} m and stalls forward progress, while a "
    f"tailwind nearly doubles it to {f(P['down']['directional']['tail']['stride'], 2)} m (arms down; calm: "
    f"{f(P['down']['gait']['stride_length']['calm'], 2)} m).",
    "<b>The policy's only response to wind is to step where it is pushed.</b> Feet land up to 7-9 cm downwind of "
    "the center of mass, but the robot does not lean into the wind, and its stance width barely changes until it "
    "is close to failure.",
    "<b>It cannot hold its course.</b> The circle drifts downwind by more than 1 m per lap from about 4-4.5 m/s, "
    f"and by 9-16 m per lap near failure; arms down ended {f(P['down']['total_downwind_m'], 0)} m downwind of its "
    "start.",
    "<b>Failure follows a breakdown of the step rhythm.</b> Steps stay locked to the policy's 0.8 s clock up to "
    f"9 m/s; above that, {f(P['out']['off_clock_pct']['9-12'], 0)}-{f(P['up']['off_clock_pct']['9-12'], 0)}% of "
    "strides break rhythm. Falls start with the wind from the side or rear quarter (+99° to +132°, or -120°), "
    "never from ahead.",
])

# ---------------------------------------------------------------- pre-training suite headline
SF = [x for x in S["suite_falls"]]
SFR = [x for x in S["suite_falls_raw"]]
SFA = [x for x in S["suite_falls_arms"]]


def _find(rows, kind, cond, angle=None, turn=None, waist=0, arms=None):
    for x in rows:
        if (x["kind"] == kind and x["condition"] == cond and (angle is None or x["angle"] == angle)
                and (turn is None or x["turn"] == turn) and (x["waist_deg"] or 0) == waist
                and (arms is None or x.get("arms", "down") == arms)):
            return x
    return None


def sf(kind, cond, angle=None, turn=None, waist=0):
    return _find(SF, kind, cond, angle, turn, waist)


def sfr(kind, cond, angle=None, turn=None, waist=0):
    return _find(SFR, kind, cond, angle, turn, waist)


def sfa(arms, turn):
    return _find(SFA, "circle", "uniform", turn=turn, arms=arms)


def ms(x):
    return "-" if x is None else f"{x['mean']:.1f} ± {x['sd']:.1f}"


CE = S["condition_effects"]
GU = S["gusts"]
TDR = S["turn_drift"]
DC = S["drag_correction"]
DM = S["drag_model"]["down_w+0"]
para("Important: Sections 1-2 use the original drag model", h2)
para("Sections 1 and 2 were run before a flaw in the drag model was found: every body part got full drag even "
     "when hidden behind another, so the wind force was about 1.7 times too large head-on and 3.4 times too large "
     "side-on. The model was then corrected (shielding plus calibration, Section 3.2), and Section 3 repeats "
     "every experiment, including the arm-pose circles, with the corrected drag and 5 seeds per case. With the "
     f"correction the robot falls at {f(DC['mean'])} m/s higher wind speeds on average (up to {f(DC['max'])} m/s). "
     "<b>Use the wind speeds in Section 3 as the no-training baseline.</b> The qualitative gait findings in "
     "Sections 1-2 (how stride, foot placement and drift respond to wind direction) still hold.")
para(f"Pre-training experiment suite, corrected drag (Section 3)", h2)
para(f"{S['suite_runs']} runs with the same policy ({S['suite_failed_runs']} failed), 5 seeds per case, "
     f"{S['suite_strides']:,} strides:")
bullets([
    f"<b>The corrected drag matches a textbook estimate:</b> a whole-robot drag coefficient of "
    f"{f(DM['cd_final_min'], 2)}-{f(DM['cd_final_max'], 2)} on the silhouette at every wind angle (raw model "
    f"{f(DM['cd_raw_min'], 2)}-{f(DM['cd_raw_max'], 2)}), and a rigid statue tips at "
    f"{f(S['statue'][0]['v_tip_sim'])} m/s head-on and {f(S['statue'][1]['v_tip_sim'])} m/s side-on, inside or just "
    "below the textbook range.",
    f"<b>Walking straight:</b> it falls at {f(sf('walk', 'uniform', 180)['mean'])} m/s with a tailwind, "
    f"{f(sf('walk', 'uniform', 0)['mean'])} m/s into a headwind, {f(sf('walk', 'uniform', -90)['mean'])} m/s with the "
    f"wind from the right but only {f(sf('walk', 'uniform', 90)['mean'])} m/s from the left. <b>Wind from the left is "
    "the policy's weak spot</b>: the drag is symmetric, but the policy fails abruptly at the same wind speed in "
    "every seed, without the usual warning signs.",
    f"<b>Gusts are the biggest hazard:</b> Dryden turbulence lowers the walking fall speed by "
    f"{f(CE['walk']['dryden_drop_min'])}-{f(CE['walk']['dryden_drop_max'])} m/s (mean "
    f"{f(CE['walk']['dryden_drop_mean'])}), down to {f(sf('walk', 'dryden', 90)['mean'])} m/s with gusty wind from "
    f"the left. The share of gusts followed by a fall rises from 0% below 8 m/s to "
    f"{f(GU['by_speed'][-2]['fell_pct'], 0)}% at {GU['by_speed'][-2]['lo']}-{GU['by_speed'][-2]['hi']} m/s.",
    f"<b>Leaning into the wind helps a lot:</b> a 20° forward waist lean raises the headwind fall speed from "
    f"{f(sf('walk', 'uniform', 0)['mean'])} to {f(sf('walk', 'uniform', 0, waist=20)['mean'])} m/s walking and from "
    f"{f(sf('stand', 'uniform', 0)['mean'])} to {f(sf('stand', 'uniform', 0, waist=20)['mean'])} m/s standing; it costs "
    "about as much with the wind from behind.",
    f"<b>Turning direction matters on circles:</b> arms down, counter-clockwise circles fail at "
    f"{ms(sfa('down', 0.5))} m/s but clockwise ones at {ms(sfa('down', -0.5))} m/s. Falls start with the wind from "
    "the outside of the turn, which on clockwise circles is the robot's weak left side.",
    f"<b>Turning in place</b> fails at {f(sf('turn', 'uniform', turn=0.5)['mean'])}-"
    f"{f(sf('turn', 'uniform', turn=-0.5)['mean'])} m/s; the robot drifts {f(TDR['4'])} m per turn at 4 m/s and "
    f"{f(TDR['8'])} m per turn at 8 m/s.",
    f"<b>A log wind profile</b> carries {f(100 * (1 - 1 / S['log_drag_ratio']), 0)}% less drag than a uniform wind "
    f"with the same speed at 1 m, and raises the walking fall speed by {f(CE['walk']['log_gain_mean'])} m/s on "
    "average (most with side winds, where leg drag matters).",
    "<b>The XCoM margin</b> drops steeply before most falls and is a good training signal, but not before the "
    "sudden left-wind failure.",
])

table([
    ["Arm pose", "Last full circle", "Fell during lap at", "Wind direction at fall onset*",
     "Drag range, last full lap", "Circle drift, last full lap"],
    *[[p, f"{f(P[p]['last_full'])} m/s", f"{f(P[p]['fall_speed'])} m/s", deg(P[p]["fall_onset_from_deg"]),
       f"{f(P[p]['last_drag_min'])}-{f(P[p]['last_drag_max'])} N", f"{f(P[p]['last_drift'])} m"] for p in POSES],
], [0.75 * inch, 1.0 * inch, 1.0 * inch, 1.35 * inch, 1.3 * inch, 1.35 * inch],
    cap="Wind tolerance by arm pose. *Where the wind came from relative to the robot's heading when its lean "
        "first passed 20° (0° = headwind, +90° = from its left, ±180° = tailwind).")

# ============================================================================ setup
story.append(PageBreak())
para("1. Setup", h1)
para("1.1 Robot and walking policy", h2)
para("The robot is Unitree's 29-joint G1 model (<font face='Courier'>g1_29dof.xml</font> from Unitree's "
     f"<font face='Courier'>unitree_rl_gym</font> repository; {f(S['robot_mass'])} kg, {S['n_bodies']} bodies), "
     "simulated in MuJoCo 4.0.1 at a 2 ms physics step. Walking is produced by Unitree's pretrained G1 policy "
     "(<font face='Courier'>motion.pt</font>), a neural network that controls the 12 leg joints at 50 Hz through PD "
     "control. Its inputs are the body's angular velocity and orientation, a velocity command, the leg joint angles "
     "and velocities, its previous action, and a fixed 0.8 s gait clock; the clock sets the step rhythm.")
para("The policy was trained on Unitree's 12-joint G1, in which the torso, head and arms are fused rigidly to "
     "the pelvis. To give every part of the robot its own aerodynamic drag, the 29-joint model was used with its 3 "
     "waist and 14 arm joints <i>locked</i> at a chosen pose: each joint was removed and its angle baked into the "
     "body's pose. Locked parts stay separate bodies, so their drag depends on where they are, while the dynamics "
     "match the rigid upper body the policy was trained with. Leaving these joints actuated with PD control made "
     "the upper body sway by up to 0.48 rad, and the leg policy fell within about one second without any wind. "
     "The baked poses match the joint-driven poses to within 10<super>-15</super> m. The leg joints were given the "
     "armature, damping and friction of the 12-joint training model.")
figure(FIG / "arm_poses.png", "The four arm poses tested, left to right: <b>bent</b> (elbows bent, forearms "
       "forward; the pose fused into Unitree's 12-joint model), <b>down</b> (relaxed at the sides), <b>out</b> "
       "(held out sideways) and <b>up</b> (raised overhead).")

para("1.2 Wind and drag model", h2)
para("Wind is modelled with MuJoCo's built-in fluid model: air density 1.225 kg/m<super>3</super>, viscosity "
     "1.8×10<super>-5</super> Pa·s, and a uniform wind velocity that is horizontal and blows toward +y in every "
     "run. MuJoCo's default fluid model approximates each <i>body</i> as a box with the same inertia, which "
     "ignores shape and merges rigidly attached parts. Instead, its ellipsoid model was enabled on every visual "
     "mesh: each mesh gets a fitted ellipsoid and feels blunt and slender drag, angular drag, Kutta and Magnus lift "
     "and added mass, based on its own velocity relative to the air. That gives "
     f"{S['n_parts']} drag parts across all {S['n_bodies']} bodies, including the head, logo and each hand; no body "
     "falls back to the box model. Visual meshes were used rather than collision meshes, so that duplicated "
     "geometry is not counted twice.")
para("MuJoCo reports only the total aerodynamic force. To measure each part separately, the model is "
     "re-evaluated in a scratch copy with only that part active: other bodies are made massless, which the fluid "
     "model skips, and the part's sibling meshes are switched off. The parts add up to MuJoCo's total to within "
     "10<super>-14</super> N; this was checked more than 600 times while walking in wind, for all four arm poses.")
table([
    ["Model, robot standing, 20 m/s side wind", "Drag parts", "Total drag"],
    ["12-joint G1, box per body (MuJoCo default)", S["drag20_box_12dof"]["parts"], f"{f(S['drag20_box_12dof']['total'])} N"],
    ["29-joint G1, box per body", S["drag20_box_29dof"]["parts"], f"{f(S['drag20_box_29dof']['total'])} N"],
    ["12-joint G1, ellipsoid per mesh", S["drag20_shape_12dof"]["parts"], f"{f(S['drag20_shape_12dof']['total'])} N"],
    ["<b>29-joint G1, ellipsoid per mesh (used here)</b>", S["drag20_shape_29dof"]["parts"],
     f"<b>{f(S['drag20_shape_29dof']['total'])} N</b>"],
], [3.6 * inch, 1.0 * inch, 1.0 * inch],
    cap="Drag model comparison. The default box model under-estimates drag by more than half.")
figure(FIG / "wind_arrows.png", "The G1 walking with a 9 m/s wind from its right (arms down). Blue: wind "
       "direction. Orange: drag on each part, drawn pointing into it from the upwind side. Red: total drag, "
       "aimed at the drag-weighted push point. Arrow lengths are scaled up for this still image.", width=PAGE_W * 0.7)

para("1.3 Experiment protocol", h2)
bullets([
    "<b>Command:</b> 0.5 m/s forward and 0.5 rad/s turning (counter-clockwise), which traces a circle of 1 m radius "
    f"in calm air (one lap took {f(P['up']['calm_lap_time'])}-{f(P['down']['calm_lap_time'])} s).",
    "<b>Laps:</b> after 2 s of walking in calm air, each lap lasts until the robot's heading has turned a full "
    "360°, with the wind held constant. The first lap is in calm air.",
    "<b>Wind steps:</b> between laps the wind rises by 0.5 m/s, smoothly over 1 s; this ramp is not part of any "
    "lap. A lap that takes more than 3 times the calm lap time is ended as incomplete and the next one starts.",
    "<b>Fall:</b> the pelvis drops below 0.5 m. The fall's <i>onset</i> is the first moment in the final lap "
    "when the lean from vertical passes 20°.",
    "<b>Wind direction</b> is reported relative to the robot's heading, as where the wind comes <i>from</i>: "
    "0° = headwind, +90° = from its left, -90° = from its right, ±180° = tailwind.",
    "<b>Recording:</b> drag (total, by body group and in the robot's frame), lean, velocities and position at "
    "50 Hz; foot contact forces, foot and center-of-mass positions, and leg joint angles and torques at 500 Hz.",
    "The simulation is deterministic: an independent rerun reproduced every lap and stride exactly.",
])

para("1.4 Gait analysis", h2)
para("A foot is in contact when its ground reaction force exceeds 15 N (the robot weighs about 344 N); contacts "
     "or gaps shorter than 20 ms are treated as noise. A <b>stride</b> runs from one foot's touchdown to that "
     "foot's next touchdown. Strides that span a lap boundary or a wind ramp are discarded. For each stride the "
     "analysis computes:")
bullets([
    "<b>Timing:</b> stride time, and the duty factor (stance time divided by stride time).",
    "<b>Geometry:</b> stride length, and step width (the sideways distance to the other foot at touchdown, in "
    "the heading frame).",
    "<b>Foot clearance:</b> the swing foot's highest point above its landing height.",
    "<b>Foot placement:</b> where the foot lands relative to the center of mass, including the distance "
    "downwind.",
    "<b>Loads:</b> peak normal contact force, and peak hip and ankle joint torques during stance.",
    "<b>Conditions:</b> the wind speed and the wind direction relative to the robot at touchdown.",
])

# ============================================================================ results
para("2. Results", h1)
para("2.1 Wind tolerance and arm pose", h2)
para("All four poses walked full circles up to 9-10.5 m/s (Table 1). The drag on the robot is almost the same "
     "for every pose (Figure 3, left), yet the wind speed at which it falls differs by 2 m/s. With arms raised, "
     "the robot fell at the lowest wind speed and with the least drag: "
     f"{f(P['up']['last_drag_mean'])} N on average in its last full lap, against {f(P['down']['last_drag_mean'])} N "
     "with arms down. Raised arms move part of the push and the center of mass higher, which gives the same drag "
     "more leverage to tip the robot. With arms bent, the robot got through the 11 m/s lap only partly (it could "
     "not finish the turn) and fell at 11.5 m/s.")
figure(RUN / "compare_arm_poses.png", "Left: mean drag along the wind per lap for each arm pose. Right: wind "
       "speed of the lap in which the robot fell.")

para("2.2 Drag", h2)
cda = [P[p]["CdA"] for p in POSES]
para("Mean drag per lap follows the square of wind speed closely, with an effective drag area C<sub>d</sub>A of "
     f"{f(min(cda), 3)}-{f(max(cda), 3)} m<super>2</super> across the poses (fitted to "
     "F = ½ρC<sub>d</sub>Av<super>2</super> over all full laps). At 10 m/s that is about 26 N. Direction "
     "matters only modestly: in the strongest full laps, drag stayed within about 15% of the lap mean. It was "
     "highest with the wind from the front-right (-41° to -63°). With a tailwind it was 13-21% lower than with a "
     "headwind, because a robot walking with the wind meets less relative airspeed. In the last full lap the legs "
     f"carried about 45% of the drag, the torso and head about 29%, and the arms about a quarter (arms down: legs "
     f"{f(P['down']['group_drag_top']['drag_legs'])} N, torso+head {f(P['down']['group_drag_top']['drag_torso_head'])} N, "
     f"arms {f(P['down']['group_drag_top']['drag_arms'])} N).")
figure(RUN / "down" / "drag_by_part.png", "Drag along the wind by body group, against wind direction, in the "
       "strongest full lap (10 m/s, arms down).", width=PAGE_W * 0.68)

para("2.3 How wind direction changes walking", h2)
para("Figure 5 shows, for arms down, how drag, lean, forward speed and sideways drift depend on the wind's "
     "direction; each line is one lap at one wind speed. Table 3 summarizes the laps at 7.5 m/s and above by "
     "quarter. Drag changes little around the circle, but the robot's motion changes a great deal:")
bullets([
    "<b>Headwind:</b> forward speed drops from the commanded 0.5 m/s to about zero, and at 10 m/s the robot is "
    "pushed backwards at up to 0.6 m/s.",
    "<b>Tailwind:</b> the robot is pushed forward to 0.7-0.8 m/s.",
    "<b>Side wind:</b> it drifts sideways away from the wind at 0.3-0.5 m/s.",
    "<b>Lean</b> stays at 3-6° on average, whatever the direction, until a fall begins.",
])


def dir_rows(p):
    D = P[p]["directional"]
    return [[sec, f(D[sec]["drag"]), f(D[sec]["v_fwd"], 2), f(D[sec]["v_left"], 2), f(D[sec]["lean"]),
             f(D[sec]["stride"], 2), f(D[sec]["place_dw"]), f(D[sec]["clear"]), f(D[sec]["hip"])]
            for sec in ("head", "from left", "from right", "tail")]


hdr = ["Wind from", "Drag (N)", "Forward speed (m/s)", "Sideways speed, + left (m/s)", "Lean (°)",
       "Stride length (m)", "Foot lands downwind (cm)", "Foot clearance (cm)", "Peak hip-roll torque (N·m)"]
wcol = [0.78 * inch] + [0.69 * inch] * 8
table([hdr, *dir_rows("down")], wcol,
      cap="Arms down, laps at 7.5 m/s and above, grouped by where the wind came from (head: -45° to 45°; from "
          "left: 45° to 135°; from right: -135° to -45°; tail: the rest). Drag, speeds and lean are means over "
          "50 Hz samples; gait measures are stride medians.")
figure(RUN / "down" / "by_wind_angle.png", "Arms down: drag, lean, forward speed and sideways drift against the "
       "wind's direction relative to the robot. One line per lap, coloured by that lap's wind speed; dashed = "
       "the lap in which it fell.")

para("Because the robot is pushed downwind on part of every lap and cannot fully recover, its circle drifts "
     "(Figure 6). Drift passes 1 m per lap at 4-4.5 m/s for every pose and reaches 9-16 m per lap near failure. "
     "From about 8-9 m/s, laps also take longer (up to 25 s against 14 s in calm air), because turning into the "
     "wind becomes slow.")
figure(RUN / "down" / "paths.png", "Arms down: the robot's path, with distance downwind on the horizontal "
       "axis. One circle per wind speed; the robot ends about 74 m downwind of its start.")
figure(RUN / "down" / "per_lap.png", "Arms down, per lap: drag (line = mean, band = range over headings), "
       "lean (max and mean) and how far the circle's center moved. The dashed red line marks the lap in which "
       "it fell.")

# ---------------------------------------------------------------- gait
para("2.4 How wind changes the gait", h2)
para("Figure 8 compares the gait measures of all four poses against wind speed, and Table 4 compares the calm "
     "lap with the strongest full lap. Several measures stay almost unchanged up to about 8 m/s and then "
     "change sharply:")
bullets([
    "<b>Rhythm:</b> stride time stays at exactly 0.80 s, the policy's clock, up to 9 m/s. The wind can change "
    "where and how the robot steps, but not how often.",
    "<b>Duty factor</b> stays at about 0.55 in the median, but varies much more from stride to stride in strong "
    "wind.",
    "<b>Foot placement:</b> feet land progressively further downwind of the center of mass, about 6-8 cm at "
    "the strongest full lap. The trend is the same for all four poses.",
    "<b>Loads:</b> peak hip-roll torque rises 15-35% and peak ankle-roll torque 20-45%; peak ground reaction "
    "force rises from about 490-520 N to as much as 715 N.",
    "<b>Step width and foot clearance</b> change by only a few centimetres before failure.",
])
figure(RUN / "gait_vs_wind_speed.png", "Gait measures against wind speed for all four arm poses. Line = median "
       "per lap; band = middle 50% of strides; full laps only.")


def g(p, c, n=2, scale=1.0):
    G = P[p]["gait"][c]
    return f"{G['calm'] * scale:.{n}f} / {G['top'] * scale:.{n}f}"


table([
    ["Arm pose (calm / strongest full lap)", "Stride time (s)", "Duty factor", "Stride length (m)", "Step width (m)",
     "Foot clearance (cm)", "Foot lands downwind (cm)", "Peak hip-roll torque (N·m)", "Peak ankle-roll torque (N·m)"],
    *[[f"{p} (0 / {f(P[p]['last_full'])} m/s)", g(p, "stride_time"), g(p, "duty_factor"), g(p, "stride_length"),
       g(p, "step_width"), g(p, "clearance_cm", 1), g(p, "place_downwind", 1, 100), g(p, "peak_tau_hip_roll", 1),
       g(p, "peak_tau_ankle_roll", 1)] for p in POSES],
], [1.05 * inch] + [0.69 * inch] * 8, cap="Gait in the calm lap against the strongest full lap (stride medians).")

para("Wind direction has a much larger effect on the gait than wind speed (Figure 9, Table 3). With arms down, "
     "at 7.5 m/s and above:")
bullets([
    f"<b>Headwind:</b> stride length falls to {f(P['down']['directional']['head']['stride'], 2)} m; the robot "
    "takes short steps and stalls.",
    f"<b>Tailwind:</b> strides grow to {f(P['down']['directional']['tail']['stride'], 2)} m, with feet lifted "
    f"higher ({f(P['down']['directional']['tail']['clear'])} cm) and landing furthest downwind "
    f"({f(P['down']['directional']['tail']['place_dw'])} cm); the robot is catching itself as it is pushed "
    "forward.",
    f"<b>Side winds</b> give the highest hip-roll torques ({f(P['down']['directional']['from left']['hip'])}-"
    f"{f(P['down']['directional']['from right']['hip'])} N·m), which fits with falls starting with the wind from "
    "the side or rear quarter.",
])
para("The headwind-tailwind pattern in stride length and foot placement holds for every arm pose. The hip-torque "
     "pattern is less consistent: with arms bent, a headwind gives the highest hip-roll torque "
     f"({f(P['bent']['directional']['head']['hip'])} N·m). With calm air, the poses already differ: stride length ranges "
     f"from {f(P['down']['gait']['stride_length']['calm'], 2)} m (arms down) to "
     f"{f(P['bent']['gait']['stride_length']['calm'], 2)} m (arms bent), because the arm pose moves the center of "
     "mass and the policy responds to that.")
figure(RUN / "down" / "gait_by_wind_angle.png", "Arms down: gait measures against wind direction, with laps "
       "pooled into four wind-speed bands. Point = median per 30° of heading; band = middle 50% of strides.")

para("2.5 How it fails", h2)
para("The policy shows no wind-specific balance strategy. It does not lean into the wind or widen its stance; "
     "it steps where it is pushed. That is enough up to about 9 m/s. Beyond that the steps stop following the "
     f"clock: {f(P['out']['off_clock_pct']['9-12'], 0)}-{f(P['up']['off_clock_pct']['9-12'], 0)}% of strides in "
     "laps at 9 m/s and above are more than 50 ms off the 0.8 s rhythm (none below 9 m/s), and a fall follows "
     "within a lap or two. In three of the four poses the fall began with the wind from the left and behind "
     "(+99° to +132°) while the robot was being pushed backwards out of its left turn: it had turned -24° to -47° "
     "into the lap. With arms out, the fall began with the wind from the right and behind (-120°). No fall "
     "began with a headwind.")
para("Falls happen at much lower wind speeds in this protocol than in a quick continuous ramp. When the wind "
     "rose continuously by 0.5 m/s every second with arms down, the robot only fell at about 15 m/s; holding each "
     "speed for a full circle exposes it to its worst direction at every speed.")

# ---------------------------------------------------------------- turn direction
CW = S["cw"]
TM = S["turn_mirror"]
para("2.6 Turning clockwise", h2)
para("The experiment was repeated walking clockwise (turn rate -0.5 rad/s), with everything else unchanged, to "
     "separate the effect of left- and right-side winds from the direction of the turn. Table 5 compares the single "
     "runs; Section 3.7 repeats both directions with 5 seeds and the corrected drag.")
table([
    ["Arm pose", "Fell at, counter-clockwise", "Fell at, clockwise", "Fall onset wind from, counter-clockwise",
     "Fall onset wind from, clockwise"],
    *[[p, f"{f(P[p]['fall_speed'])} m/s", f"{f(CW[p]['fall_speed'])} m/s"
       + (f" (could not finish {', '.join(f(x) for x in CW[p]['incomplete_laps'])} m/s laps)" if CW[p]['incomplete_laps'] else ""),
       deg(P[p]["fall_onset_from_deg"]), deg(CW[p]["fall_onset_from_deg"])] for p in POSES],
], [0.7 * inch, 1.25 * inch, 1.75 * inch, 1.45 * inch, 1.45 * inch],
    cap="Single runs (one per pose and direction), counter-clockwise against clockwise.")
bullets([
    "<b>Fall speed moved by up to 2.5 m/s in both directions</b> (two poses better clockwise, one worse, one the "
    "same), so a single run's fall speed is only good to about ±2 m/s; the seeded repeats confirm this.",
    "<b>The side the robot fails on flips with the turn.</b> In three of four poses the fall began from the "
    "mirror-image direction (bent +99° to -91°, out -120° to +123°, up +132° to -146°). Relative to the turn, "
    "arms bent and up fail with the wind from the inside of the turn and slightly behind; arms out with the "
    "wind from the outside and behind. Arms down was the exception (+101° and +30°).",
    "<b>The overall response to wind direction does not depend on the turn.</b> At matched wind speeds, forward "
    "speed, sideways drift and stride length follow almost the same curves in both directions (Figure 11).",
    "<b>The left-right stride asymmetry comes from the turn.</b> At 7.5-9 m/s, turning left, strides were "
    "0.07-0.14 m longer with the wind from the left than from the right; turning right, that gap shrank or "
    "reversed (Table 6). A wind from the inside of the turn gives longer strides.",
    "<b>Hip-roll torque:</b> turning clockwise, wind from the left (the outside of the turn) raised peak "
    "hip-roll torque to 37-51 N·m; turning counter-clockwise the averages by quarter were flat (27-32 N·m), "
    "with only a narrow peak near -75° (39 N·m, arms down).",
])
table([
    ["Arm pose", "Turn", "Stride, wind from left (m)", "Stride, wind from right (m)", "Stride, headwind (m)",
     "Stride, tailwind (m)", "Hip-roll torque, from left (N·m)", "Hip-roll torque, from right (N·m)"],
    *[[p, lab, f(TM[f'{p}_{k}']['stride']['left'], 2), f(TM[f'{p}_{k}']['stride']['right'], 2),
       f(TM[f'{p}_{k}']['stride']['head'], 2), f(TM[f'{p}_{k}']['stride']['tail'], 2),
       f(TM[f'{p}_{k}']['hip']['left']), f(TM[f'{p}_{k}']['hip']['right'])]
      for p in POSES for k, lab in (("ccw", "counter-clockwise"), ("cw", "clockwise"))],
], [0.6 * inch, 1.05 * inch] + [0.87 * inch] * 6,
    cap="Matched wind speeds (full laps at 7.5-9 m/s): stride medians by wind quarter, both turn directions.")
TD = ROOT / "runs" / "turn_direction"
figure(TD / "compare_falls.png", "Single runs: wind speed at which the robot fell (left) and where the wind came "
       "from when the fall started (right), counter-clockwise against clockwise.")
figure(TD / "compare_by_angle.png", "Arms down, both turn directions at the same wind speeds (full laps at "
       "7.5-10 m/s): forward speed, sideways drift, stride length and peak hip-roll torque against wind direction.")

# ============================================================================ suite
SUITE = ROOT / "runs" / "suite_v3" / "plots"
story.append(PageBreak())
para("3. Pre-training experiment suite (corrected drag)", h1)
cnt = S["suite_counts"]
para("These experiments use the same pretrained policy, with no training, and the corrected drag model "
     "(Section 3.2). They isolate the effect of wind direction without turning, add realistic wind (a log profile "
     "and Dryden gusts), test turning in place, a leaning torso and the four arm poses, repeat every case with 5 "
     "seeds, and log balance margins that can later serve as training signals. Arms are down except in Section "
     f"3.7. {S['suite_runs']} runs ({cnt['walk']} walking, {cnt['stand']} standing, {cnt['turn']} turning, "
     f"{cnt['circle']} circles) took 92 minutes on 14 CPU workers; every run ended in a fall, so every case has a "
     "measured fall speed. <b>Together they form the no-training baseline</b> (Section 3.13) for comparing a "
     "trained policy.")

para("3.1 Methods", h2)
bullets([
    "<b>Standing (experiment 1):</b> the policy with a zero speed command, heading held fixed; the policy keeps "
    "stepping in place, because it was trained to walk, not to stand. Wind from 0°, ±90° and 180°.",
    "<b>Statue (tipping check, experiment 1):</b> the robot made fully rigid, every leg joint locked at the "
    "standing pose, in a uniform wind rising by 0.1 m/s every second. Tipping starts when the lean grows 5° past "
    "its settled value. See 3.2.",
    "<b>Turning in place (experiment 2):</b> 0 m/s forward, ±0.5 rad/s, so the wind sweeps all the way round the "
    "robot without any forward walking; one full turn per wind level.",
    "<b>Walking straight at a fixed angle to the wind (experiment 3):</b> 0.5 m/s forward; a heading controller "
    "sets the turn command (1.5 × heading error, limited to ±0.8 rad/s) to hold the robot at 0°, ±45°, ±90°, "
    "±135° or 180° to the wind. It held the heading to within a median of "
    f"{f(S['heading_prev_level_deg']['median'])}° (90th percentile {f(S['heading_prev_level_deg']['p90'])}°) "
    "in the wind level before each fall.",
    "<b>Circles (experiment 4):</b> the original 1 m circle protocol, both turn directions, uniform wind, one "
    "full lap per wind level; arms down, and also bent, out and up (the Section 1-2 poses).",
    "<b>Leaning (experiment 5):</b> the waist pitch joint locked at -10° (back), +10° or +20° (forward) instead "
    "of 0°, standing and walking, with the wind from ahead, behind or the left. The policy never saw a leaning "
    "torso in training.",
    "<b>Wind levels:</b> start at 0.5 m/s and rise by 0.5 m/s (1 s ramp); each level is held for 8 s (walk and "
    "stand, steady wind), 20 s (with gusts, since gust time scales are several seconds) or one full turn or lap "
    "(turning, circles), until the robot falls (pelvis below 0.5 m).",
    "<b>Wind conditions:</b> <i>uniform</i> (steady, the same speed at every height); <i>log</i> (experiment 8: "
    "steady, atmospheric log profile u(z) = u<sub>ref</sub> ln(z/z<sub>0</sub>) / ln(z<sub>ref</sub>/z<sub>0</sub>), "
    "z<sub>ref</sub> = 1 m, z<sub>0</sub> = 0.03 m, open terrain; speeds are given at 1 m); <i>Dryden</i> "
    "(experiment 7: uniform plus gusts) and <i>log + Dryden</i>. With the log profile every part feels the wind "
    "at its own height; its drag is computed separately and applied as an external force.",
    "<b>Dryden gusts:</b> the MIL-HDBK-1797 low-altitude turbulence model, horizontal components only. Along- and "
    "cross-wind gusts come from shaping filters with length scales L<sub>u</sub> = 23.1 m and L<sub>v</sub> = 11.5 m "
    "(altitude clamped at 10 ft) and intensity σ = 0.196 × mean wind, advected past the robot at the mean wind "
    "speed (Taylor's frozen turbulence). The gust is the same at every height and body part. Checked over 20 "
    "minutes of simulated wind: σ/mean 0.18-0.20 and the along-wind time scale matches L<sub>u</sub>/V.",
    "<b>Seeds (experiment 9):</b> 5 per case. A seed changes the starting leg-joint angles (±0.02 rad), the "
    "starting phase of the policy's gait clock (0-0.8 s extra settling) and the gust sequence.",
    "<b>Balance margins:</b> the <i>CoP margin</i> is the distance from the center of pressure to the edge of the "
    "support polygon (the convex hull of robot-floor contact points), positive inside. The <i>XCoM margin</i> is "
    "the same for the extrapolated center of mass, c + v / sqrt(g / c<sub>z</sub>) (Hof, 2005), with v the "
    "whole-body center-of-mass velocity; negative means a step is needed to recover. Walking has a negative XCoM "
    "margin much of the time, because each step recovers it.",
    "<b>Fall events:</b> the fall time, and the fall onset: the first moment in the final level with lean over "
    "20°, with the wind speed (mean and instantaneous) and the wind's angle to the heading at that moment.",
    "<b>Rhythm break:</b> a stride whose duration differs from the policy's 0.8 s gait clock by more than 0.05 s.",
])

para("3.2 Drag model: check and correction", h2)
para("Pushed slowly by the wind, a rigid robot starts to tip when the wind's moment about the downwind edge of "
     "its support polygon equals the weight's moment, m g d. Table 7 compares the simulated tipping speed with "
     "two hand calculations. The first uses the simulator's own drag moment, which checks that the simulated "
     "tipping obeys statics. The second is an independent textbook estimate, ½ρC<sub>d</sub>A h v<super>2</super> = "
     "m g d, using the robot's actual silhouette area A seen from upwind and its centroid height h (from the "
     "drag meshes' triangles), with a drag coefficient C<sub>d</sub> of 1.0-1.3 for a blunt, human-like body.")
ST, STR = S["statue"], S["statue_raw"]
lab4 = {0: "headwind", 90: "from left", 180: "tailwind", -90: "from right"}
table([
    ["Wind from", "Lever arm d (m)", "Silhouette area (m²)", "Raw model: drag at 10 m/s (N)",
     "Raw model: tips at (m/s)", "Corrected: drag at 10 m/s (N)", "Corrected: tips, simulation (m/s)",
     "Corrected: hand calc., model moment (m/s)", "Textbook, C<sub>d</sub> 1.0-1.3 (m/s)"],
    *[[lab4[int(x["wind_from_deg"])], f(x["lever_m"], 3), f(x["silhouette_area_m2"], 3), f(xr["drag_10ms_N"]),
       f(xr["v_tip_sim"]), f(x["drag_10ms_N"]), f(x["v_tip_sim"]), f(x["v_tip_model_moment"]),
       f"{f(x['v_tip_textbook_lo'])}-{f(x['v_tip_textbook_hi'])}"] for x, xr in zip(ST, STR)],
], [0.78 * inch] + [0.68 * inch] * 8,
    cap=f"Tipping-point validation, rigid robot ({f(ST[0]['mass'])} kg), arms down: raw and corrected drag model.")
DD = S["drag_diag"]
para("<b>What was wrong.</b> With the raw model the simulation matched the hand calculation with the model's own "
     "drag to within 2%, so the simulated tipping obeyed statics, but the drag itself was far larger than the "
     "textbook estimate. Table 8 shows why: each part's own drag coefficient is plausible, but every part got full "
     "drag even when hidden behind another, so overlapping parts were counted more than once. Side-on, one leg is "
     f"behind the other and the parts' projected areas add up to {f(DD['side']['overlap'], 1)} times the silhouette.")
table([
    ["View", "Silhouette area (m²)", "Sum of per-part projected areas (m²)", "Overlap factor",
     "Raw model C<sub>d</sub>A (m²)", "Implied C<sub>d</sub> on silhouette", "Mean C<sub>d</sub> per part"],
    *[[nm, f(DD[k]["silhouette_m2"], 3), f(DD[k]["sum_parts_m2"], 3), f(DD[k]["overlap"], 2), f(DD[k]["model_CdA_m2"], 3),
       f(DD[k]["Cd_vs_silhouette"], 2), f(DD[k]["Cd_vs_parts"], 2)]
      for k, nm in (("front", "head-on"), ("side", "side-on"))],
], [0.8 * inch, 0.95 * inch, 1.35 * inch, 0.8 * inch, 0.95 * inch, 1.05 * inch, 1.0 * inch],
    cap="Why the raw model's drag was too large (robot standing, arms down).")
para("<b>The correction</b> (<font face='Courier'>shield.py</font>) has two steps:")
bullets([
    "<b>Shielding.</b> For wind from every 10° around the robot, the drag meshes are rendered from far upwind "
    "(a near-orthographic view, 2.3 mm pixels) with each pixel labelled by the part it shows. A part's "
    "<i>visible fraction</i> is the share of its own projected area that is not hidden behind another part. At "
    "run time every part's drag coefficients are multiplied by its visible fraction at the current wind angle "
    "relative to the pelvis heading (interpolated between the 10° steps), so the parts together see exactly the "
    "silhouette. Side-on, for example, the far shoulder, wrist and hip get no drag at all.",
    f"<b>Calibration.</b> One factor ({f(DM['scale'], 3)} for arms down) scales all parts so the whole-robot drag "
    f"coefficient on the silhouette averages {f(DM['cd_target'], 2)} over all wind angles, the middle of the "
    "textbook range.",
    "The table is computed in the standing posture, once per arm pose and waist lean (7 tables, cached in "
    "<font face='Courier'>runs/shield/</font>). Leg motion while walking changes the shielding slightly; that is "
    "not captured.",
])
table([
    ["Pose", "Silhouette head-on (m²)", "Silhouette side-on (m²)", "Raw C<sub>d</sub> head / side",
     "Corrected C<sub>d</sub> head / side", "Corrected C<sub>d</sub> range, all angles", "Calibration factor"],
    *[[lab, f(S["drag_model"][k]["sil_head"], 3), f(S["drag_model"][k]["sil_side"], 3),
       f"{f(S['drag_model'][k]['cd_raw_head'], 2)} / {f(S['drag_model'][k]['cd_raw_side'], 2)}",
       f"{f(S['drag_model'][k]['cd_final_head'], 2)} / {f(S['drag_model'][k]['cd_final_side'], 2)}",
       f"{f(S['drag_model'][k]['cd_final_min'], 2)}-{f(S['drag_model'][k]['cd_final_max'], 2)}",
       f(S["drag_model"][k]["scale"], 3)]
      for k, lab in (("down_w+0", "arms down"), ("bent_w+0", "arms bent"), ("out_w+0", "arms out"),
                     ("up_w+0", "arms up"), ("down_w-10", "waist -10°"), ("down_w+10", "waist +10°"),
                     ("down_w+20", "waist +20°"))],
], [0.85 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch, 1.1 * inch, 1.15 * inch, 0.85 * inch],
    cap="Whole-robot drag coefficient on the silhouette, raw and corrected, for every pose used in the suite.")
figure(FIG / "drag_cd.png", "Whole-robot drag coefficient on the silhouette against wind angle (standing, arms "
       "down): raw model and corrected model, with the textbook range.", width=PAGE_W * 0.9)
para(f"With the correction the statue tips at {f(ST[0]['v_tip_sim'])} m/s head-on (textbook "
     f"{f(ST[0]['v_tip_textbook_lo'])}-{f(ST[0]['v_tip_textbook_hi'])}) and {f(ST[1]['v_tip_sim'])} m/s side-on "
     f"(textbook {f(ST[1]['v_tip_textbook_lo'])}-{f(ST[1]['v_tip_textbook_hi'])}), against "
     f"{f(STR[0]['v_tip_sim'])} and {f(STR[1]['v_tip_sim'])} m/s with the raw model, and it still matches its own "
     "hand calculation within 3%.")

CONDS = ("uniform", "log", "dryden", "log_dryden")
para("3.3 Standing in wind (experiment 1)", h2)
table([
    ["Wind from", "Uniform, steady (m/s)", "Log profile, steady (m/s)", "Uniform + Dryden gusts (m/s)",
     "Log + Dryden gusts (m/s)", "Rigid statue tips at (m/s)"],
    *[[lab4[a], *[ms(sf("stand", c, a)) for c in CONDS],
       f([x for x in ST if int(x["wind_from_deg"]) == a][0]["v_tip_sim"])] for a in (0, 180, 90, -90)],
], [0.95 * inch, 1.05 * inch, 1.05 * inch, 1.15 * inch, 1.15 * inch, 1.05 * inch],
    cap="Standing: the policy with a zero speed command (it steps in place), fall wind speed, mean ± SD over 5 "
        "seeds, against the rigid statue. Log profile speeds are at 1 m height.")
para("Stepping beats the rigid statue against front and back winds, because the robot can step forward or back "
     "to catch itself. Sideways it does much worse (about 15 against 25 m/s): stepping in place spends most of the "
     "time on one foot, a far narrower base than standing on two. Left and right side winds are now almost the "
     f"same when standing. Gusts lower the standing fall speed by {f(CE['stand']['dryden_drop_min'])}-"
     f"{f(CE['stand']['dryden_drop_max'])} m/s.")

para("3.4 Turning in place (experiment 2)", h2)
TBA = S["turn_by_angle"]
para(f"Turning on the spot at ±0.5 rad/s, the robot fell at {ms(sf('turn', 'uniform', turn=0.5))} m/s turning "
     f"left and {ms(sf('turn', 'uniform', turn=-0.5))} m/s turning right. It cannot hold its spot: the wind blows it "
     f"downwind by {f(TDR['2'])} m per turn at 2 m/s, {f(TDR['4'])} m at 4 m/s, {f(TDR['6'])} m at 6 m/s, "
     f"{f(TDR['8'])} m at 8 m/s and {f(TDR['10'])} m at 10 m/s, growing roughly with the drag (the square of the "
     "wind speed).")
bullets([
    f"<b>Most exposed with the wind from ahead.</b> In strong wind (levels above 60% of each run's fall speed) the "
    f"lean is largest, {f(TBA['lean_max'])}°, and the XCoM margin lowest, {f(TBA['xcom_min'], 2)} m, with the wind "
    f"nearly head-on. With the wind from behind the lean is only {f(TBA['lean_min'])}°.",
    f"<b>The fall starts at different wind angles</b> in the two directions (median "
    f"{deg(sf('turn', 'uniform', turn=0.5)['onset_from'])} turning left, "
    f"{deg(sf('turn', 'uniform', turn=-0.5)['onset_from'])} turning right).",
])
figure(SUITE / "turn_in_place.png", "Turning in place, uniform wind, 5 seeds per direction: drift per full turn "
       "against wind speed (left), and lean (middle) and XCoM margin (right) against the wind's angle to the "
       "heading in strong wind.")

para("3.5 Walking straight at a fixed angle to the wind (experiment 3)", h2)
WA = [0, 45, 90, 135, 180, -135, -90, -45]
wl = {0: "ahead (0°)", 45: "front-left (+45°)", 90: "left (+90°)", 135: "rear-left (+135°)", 180: "behind (180°)",
      -135: "rear-right (-135°)", -90: "right (-90°)", -45: "front-right (-45°)"}
table([
    ["Wind from", "Uniform, steady (m/s)", "Log profile, steady (m/s)", "Uniform + Dryden gusts (m/s)",
     "Log + Dryden gusts (m/s)", "Raw drag model, uniform (m/s)"],
    *[[wl[a] + ("*" if a == 45 else ""), *[ms(sf("walk", c, a)) for c in CONDS], ms(sfr("walk", "uniform", a))]
      for a in WA],
], [1.25 * inch, 1.1 * inch, 1.1 * inch, 1.15 * inch, 1.15 * inch, 1.05 * inch],
    cap="Walking straight at 0.5 m/s: wind speed of the level in which it fell, mean ± SD over 5 seeds. Log "
        "profile speeds are at 1 m height. *At +45° in uniform wind the robot could not hold its heading: it was "
        f"turned by up to {f(S['heading_walk_uniform_45_end_max'], 0)}° before falling.")
bullets([
    f"<b>Direction matters most.</b> A tailwind is easiest ({f(sf('walk', 'uniform', 180)['mean'])} m/s), then the "
    f"rear quarters and the right side (about 18 m/s); headwind and front quarters are harder (13-15 m/s).",
    f"<b>Wind from the left is the weak spot:</b> {f(sf('walk', 'uniform', 90)['mean'])} m/s, against "
    f"{f(sf('walk', 'uniform', -90)['mean'])} m/s from the right, although the drag is the same from both sides. "
    "With the raw model the gap was smaller (10.7 against 12.3), because the overestimated side drag felled the "
    "robot from either side before the left-side weakness showed (Section 3.6).",
    "<b>Run-to-run spread</b> is small in steady wind (SD 0.0-0.6 m/s) and larger with gusts (SD 0.5-1.4 m/s); "
    "the log profile at +45° is bimodal (12-19.5 m/s).",
    f"<b>Gusts cost {f(CE['walk']['dryden_drop_min'])}-{f(CE['walk']['dryden_drop_max'])} m/s</b> at every angle "
    f"(mean {f(CE['walk']['dryden_drop_mean'])} m/s); the worst gusty case is again wind from the left, "
    f"{ms(sf('walk', 'dryden', 90))} m/s.",
])
figure(SUITE / "fall_by_angle.png", "Fall wind speed against wind direction (mean ± 1 SD over 5 seeds): walking "
       "straight (left) and standing (right), for each wind condition.")
WG = S["walk_gait"]
para("Gait while walking straight (Figure below, uniform wind, all seeds pooled). In calm air every stride is "
     f"{f(WG['0']['0.5']['stride'], 2)} m long with a {f(WG['0']['0.5']['clear'])} cm foot clearance. Then:")
bullets([
    f"<b>A headwind shortens the stride</b> to {f(WG['0']['4.0']['stride'], 2)} m at 4 m/s and "
    f"{f(WG['0']['8.0']['stride'], 2)} m at 8 m/s, and to about 0.09 m near 10 m/s, so forward progress nearly "
    f"stops. A tailwind lengthens it to {f(WG['180']['4.0']['stride'], 2)} m and {f(WG['180']['8.0']['stride'], 2)} m, "
    "and to about 1 m near 16.5 m/s. Side winds lengthen it slightly.",
    "<b>The feet land further downwind</b> of the center of mass as the wind rises (up to about 0.16 m): the "
    "policy steps where it is pushed. Foot clearance rises from about 3 cm to 4-8 cm before a fall, and the duty "
    "factor drops from 0.55 to about 0.4.",
    f"<b>The step rhythm breaks before most falls.</b> More than half the strides break the 0.8 s rhythm from "
    f"{f(WG['0']['rhythm_onset'])} m/s into a headwind and {f(WG['-90']['rhythm_onset'])}-"
    f"{f(WG['180']['rhythm_onset'])} m/s with the wind from the right or behind, 0.2-2 m/s below the fall speed. "
    "With the wind from the left the rhythm is still intact when the robot falls. Over the whole suite, "
    f"{S['suite_rhythm_breaks']:,} of {S['suite_strides']:,} strides "
    f"({100 * S['suite_rhythm_breaks'] / S['suite_strides']:.0f}%) broke rhythm.",
])
figure(SUITE / "gait_walk.png", "Gait against wind speed, walking straight with the wind from ahead, behind, the "
       "left and the right (uniform wind, 5 seeds pooled): stride length, step width, foot clearance, foot "
       "placement downwind of the center of mass, duty factor and share of strides that break rhythm.")

para("3.6 The left side-wind failure", h2)
para(f"Walking with the wind from the left, all 5 seeds fell in the 12.0 m/s level, at about 16 N of sideways "
     "drag, with a regular step rhythm and an XCoM margin that had hardly dropped (Section 3.11). Within about one "
     "second the pelvis rolls 9-20°, the robot steps sideways faster and faster, the hip-roll torque of the "
     "upwind (left) leg peaks near 180 N·m, and it falls. With the wind from the right the same sequence needs "
     "about 38-44 N of drag (17.5 m/s) and follows a large heading error (the wind turns the robot 50-80° away). The "
     "drag model is symmetric (the statue tips at the same speed from both sides), so the asymmetry belongs to the "
     "policy. It is a sharp threshold rather than gradual weakening: a +10° or -10° waist lean moves it "
     f"({ms(sf('walk', 'uniform', 90, waist=10))} and {ms(sf('walk', 'uniform', 90, waist=-10))} m/s), and the log "
     f"profile, which takes drag off the legs, raises it to {ms(sf('walk', 'log', 90))} m/s. A trained policy "
     "should be checked specifically for this case.")

para("3.7 Circles: turn direction, arm pose and seeds (experiments 4 and 9)", h2)
SVA = S["suite_seed_values_arms"]
table([
    ["Arm pose", "Counter-clockwise, seeds 0-4 (m/s)", "Mean ± SD", "Clockwise, seeds 0-4 (m/s)", "Mean ± SD",
     "Raw model, single run ccw / cw (m/s)"],
    *[[p, ", ".join(f(v) for v in SVA[f"{p}_ccw"]), ms(sfa(p, 0.5)), ", ".join(f(v) for v in SVA[f"{p}_cw"]),
       ms(sfa(p, -0.5)), f"{f(P[p]['fall_speed'])} / {f(S['cw'][p]['fall_speed'])}"] for p in POSES],
], [0.65 * inch, 1.6 * inch, 0.8 * inch, 1.6 * inch, 0.8 * inch, 1.25 * inch],
    cap="Circles (1 m), uniform wind, corrected drag, 5 seeds per turn direction and arm pose; last column: the "
        "single runs of Sections 1-2 with the raw drag model.")
bullets([
    f"<b>Turn direction now matters.</b> Arms down, counter-clockwise circles fail at {ms(sfa('down', 0.5))} m/s and "
    f"clockwise ones at {ms(sfa('down', -0.5))} m/s, in the same lap for every seed. The fall starts with the wind "
    f"from the outside of the turn (median {deg(sfa('down', 0.5)['onset_from'])} counter-clockwise, "
    f"{deg(sfa('down', -0.5)['onset_from'])} clockwise), where it adds to the inward lean of the turn. On clockwise "
    "circles the outside is the robot's left, its weak side (Section 3.6).",
    f"<b>Arm pose:</b> arms bent forward are the most robust ({ms(sfa('bent', 0.5))} and {ms(sfa('bent', -0.5))} "
    f"m/s), arms out are as good counter-clockwise ({ms(sfa('out', 0.5))}) but weak clockwise "
    f"({ms(sfa('out', -0.5))}), and arms up are in between in both directions. Arm pose changes the drag "
    "coefficient little (Table 9); it changes the mass distribution the policy has to balance.",
    f"<b>Against the raw-model suite</b> (arms down, 5 seeds: {ms(sfr('circle', 'uniform', turn=0.5))} "
    f"counter-clockwise, {ms(sfr('circle', 'uniform', turn=-0.5))} clockwise) the counter-clockwise fall speed rises "
    "by about 3 m/s while clockwise barely changes. The single runs of Sections 1-2 vary too much between seeds "
    "to compare one to one.",
])
figure(SUITE / "circles_arms.png", "Circles by arm pose: fall wind speed for each seed, both turn directions, with "
       "mean ± SD.", width=PAGE_W * 0.9)

para("3.8 Leaning the torso (experiment 5)", h2)
LD = [-10, 0, 10, 20]
lf = {0: "facing into the wind", 180: "back to the wind", 90: "wind from the left"}
table([
    ["Case", "Wind", "Waist -10° (back)", "0°", "+10°", "+20° (forward)"],
    *[[("standing" if k == "stand" else "walking"), lf[a], *[ms(sf(k, "uniform", a, waist=w)) for w in LD]]
      for k in ("stand", "walk") for a in (0, 180, 90)],
], [0.75 * inch, 1.45 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch],
    cap="Fall wind speed (m/s, mean ± SD over 5 seeds) with the waist pitch locked at four angles; uniform wind. "
        "Positive = torso leaning forward.")
bullets([
    f"<b>Leaning into the wind raises tolerance by 18-25%.</b> Facing the wind, a 20° forward lean raises the fall "
    f"speed from {f(sf('stand', 'uniform', 0)['mean'])} to {f(sf('stand', 'uniform', 0, waist=20)['mean'])} m/s "
    f"standing and from {f(sf('walk', 'uniform', 0)['mean'])} to {f(sf('walk', 'uniform', 0, waist=20)['mean'])} m/s "
    "walking; each 10° adds 1-2.4 m/s. The forward-shifted weight balances the wind's moment, as a person leans "
    "into a gale.",
    "<b>Leaning with the wind costs about as much.</b> With the wind from behind, a forward lean lowers the fall "
    f"speed (walking {f(sf('walk', 'uniform', 180)['mean'])} to {f(sf('walk', 'uniform', 180, waist=20)['mean'])} "
    f"m/s) and a backward lean raises it ({f(sf('walk', 'uniform', 180, waist=-10)['mean'])} m/s).",
    f"<b>With the wind from the left any lean helps while walking</b> (-10°: {f(sf('walk', 'uniform', 90, waist=-10)['mean'])}, "
    f"+20°: {f(sf('walk', 'uniform', 90, waist=20)['mean'])} m/s, against {f(sf('walk', 'uniform', 90)['mean'])} "
    "upright), because it moves the policy away from the left side-wind failure (Section 3.6); standing gains "
    f"less ({f(sf('stand', 'uniform', 90)['mean'])} to {f(sf('stand', 'uniform', 90, waist=20)['mean'])} m/s).",
    "<b>For training:</b> the policy cannot lean today (the waist is locked). Letting a trained policy control "
    "the waist pitch, or the whole body's lean, is a direct way to gain wind tolerance.",
])
figure(SUITE / "lean.png", "Fall wind speed against locked waist pitch, standing (left) and walking (right), for "
       "three wind directions (mean ± SD over 5 seeds).")

para("3.9 Gusts (experiment 7)", h2)
OV = S["onset_vs_level"]
para(f"Dryden gusts lower the fall speed at every angle, by about {f(CE['walk']['dryden_drop_mean'])} m/s on "
     "average, and they spread it out (Figure below, left and middle: share of runs still standing against mean "
     "wind speed). Falls in gusty wind are triggered by gusts: at fall onset the instantaneous wind was a median "
     f"{f(OV['gust_ref_over_mean'], 2)} times the mean wind.")
para(f"To measure recovery, {GU['n']:,} gusts were picked out of the Dryden runs: along-wind peaks more than 1σ "
     "above the mean wind, at least 2 s apart. For each, the recovery time runs from the gust peak until the lean "
     "falls back to within 25% of its disturbance (cut off at 6 s); a gust followed by a fall within 6 s counts "
     f"as a fall. The median recovery is {f(GU['recovery_median'])} s (middle half {f(GU['recovery_q1'])}-"
     f"{f(GU['recovery_q3'])} s), with little change with wind speed; {f(GU['fell_pct'])}% of all gusts were "
     "followed by a fall.")
table([
    ["Mean wind (m/s)", *[f"{b['lo']}-{b['hi']}" for b in GU["by_speed"]]],
    ["Gusts", *[f"{b['n']:,}" for b in GU["by_speed"]]],
    ["Followed by a fall", *[f"{f(b['fell_pct'], 0)}%" for b in GU["by_speed"]]],
], [1.25 * inch] + [(PAGE_W - 1.25 * inch) / len(GU["by_speed"])] * len(GU["by_speed"]),
    cap="Gusts followed by a fall within 6 s, by mean wind speed (all Dryden runs, walking and standing).")
figure(SUITE / "gusts.png", "Gusts: share of runs still up against mean wind speed for each wind condition, "
       "walking (left) and standing (middle); recovery time after a gust against mean wind speed (right; median, "
       "band = middle 50%).")

para("3.10 Log wind profile (experiment 8)", h2)
para(f"At the same speed at 1 m height, a uniform wind pushes {f(S['log_drag_ratio'], 2)} times as hard as the "
     f"log profile: the log profile is slower near the ground, where the legs are. The fall speed rises "
     f"{f(CE['walk']['log_gain_min'])}-{f(CE['walk']['log_gain_max'])} m/s walking (mean "
     f"{f(CE['walk']['log_gain_mean'])}) and {f(CE['stand']['log_gain_min'])}-{f(CE['stand']['log_gain_max'])} m/s "
     "standing. Most angles gain little, because the legs carry much of the drag but little of the tipping "
     "moment, and the torso and head, above 1 m, feel slightly more wind than the reference speed. Side winds "
     "gain most (from the left 12.0 to 15.6 m/s), which suggests wind on the legs drives the side-wind failure. "
     "With gusts added the log profile also helps more (Table 11).")
figure(SUITE / "log_profile.png", "How much a uniform wind overstates the push: drag ratio uniform / log profile "
       "at the same speed at 1 m (mean over angles and seeds, band = ±1 SD).", width=PAGE_W * 0.75)

para("3.11 Balance margins", h2)
MG = S["margins"]
table([
    ["Case", "Wind from", "CoP margin, calm (cm)", "CoP margin, level before fall (cm)",
     "XCoM margin 5th pct., calm (m)", "XCoM margin 5th pct., level before fall (m)"],
    *[[x["kind"], lab4[x["angle"]], f(x["cop_calm_cm"], 2), f(x["cop_prefall_cm"], 2), f(x["xcom_p05_calm"], 2),
       f(x["xcom_p05_prefall"], 2)] for x in MG],
], [0.6 * inch, 0.9 * inch, 1.05 * inch, 1.3 * inch, 1.25 * inch, 1.4 * inch],
    cap="Balance margins in calm air and in the last wind level before the fall (uniform wind, mean over seeds).")
bullets([
    "<b>CoP margin</b> is small throughout (about 1.5 cm in calm air, falling to 0.2-0.8 cm before a fall): "
    "most of the time only one foot is on the ground, so the support polygon is a single sole. It is a weak "
    "warning signal.",
    "<b>XCoM margin</b> (5th percentile per level) sits at about -0.1 m in calm air and falls steeply 1-2 m/s "
    "before most falls, to -0.36 to -0.78 m. It is a much clearer early warning, and a good candidate for a "
    "training reward or early-termination signal. The exception is wind from the left while walking (-0.24 m): "
    "that failure comes without warning.",
])
figure(SUITE / "margins_vs_wind.png", "Balance margins against wind speed for four wind directions (uniform "
       "wind, mean over seeds ± 1 SD): walking (left) and standing (right).")

para("3.12 How much the drag correction changed the results", h2)
DCK = DC["by_kind"]
para(f"Across the {DC['n']} cases run with both drag models (arms down), the corrected drag raises the fall speed "
     f"by {f(DC['mean'])} m/s on average ({f(DC['min'])} to {f(DC['max'])}): walking {f(DCK['walk'])}, standing "
     f"{f(DCK['stand'])}, turning {f(DCK['turn'])}, circles {f(DCK['circle'])} m/s. The gain is largest for side "
     "and rear winds from the right, where the raw model had overcounted most, and smallest where the policy's own "
     "weakness, not the force, sets the limit (wind from the left, clockwise circles). All qualitative conclusions "
     "of the raw-model suite hold, except that the left-right asymmetry is now much stronger and turn direction "
     "now matters on circles.")
figure(SUITE / "drag_correction.png", "Fall speed per case with the corrected drag against the raw drag model "
       "(mean ± SD over 5 seeds; dashed line = no change).", width=PAGE_W * 0.7)

para("3.13 Baseline for comparison with a trained policy", h2)
para("<font face='Courier'>runs/suite_v3/tables/baseline.csv</font> holds one row per case (kind, wind condition, "
     "angle, turn, waist lean, arm pose): fall speed mean, SD, minimum and maximum over the seeds, last completed "
     "level, median wind angle at fall onset, share of strides that broke rhythm, and, at 4, 8 and 12 m/s, the "
     "mean lean, XCoM margin (5th percentile), CoP margin, forward speed, heading error, drift per level and drag. "
     "The same table for the raw drag model is in <font face='Courier'>runs/suite_v2/tables/baseline.csv</font>. "
     "To compare a trained policy, run it through the same protocol (same wind levels, hold times, seeds and drag "
     "model) and compare row by row. The headline numbers to beat:")
table([
    ["Case", "Steady uniform wind (m/s)", "Uniform + Dryden gusts (m/s)", "Log + Dryden gusts (m/s)"],
    ["Walk, headwind", ms(sf("walk", "uniform", 0)), ms(sf("walk", "dryden", 0)), ms(sf("walk", "log_dryden", 0))],
    ["Walk, wind from the left", ms(sf("walk", "uniform", 90)), ms(sf("walk", "dryden", 90)),
     ms(sf("walk", "log_dryden", 90))],
    ["Walk, wind from the right", ms(sf("walk", "uniform", -90)), ms(sf("walk", "dryden", -90)),
     ms(sf("walk", "log_dryden", -90))],
    ["Walk, tailwind", ms(sf("walk", "uniform", 180)), ms(sf("walk", "dryden", 180)),
     ms(sf("walk", "log_dryden", 180))],
    ["Stand, headwind", ms(sf("stand", "uniform", 0)), ms(sf("stand", "dryden", 0)),
     ms(sf("stand", "log_dryden", 0))],
    ["Stand, wind from the left", ms(sf("stand", "uniform", 90)), ms(sf("stand", "dryden", 90)),
     ms(sf("stand", "log_dryden", 90))],
    ["Circle, counter-clockwise", ms(sfa("down", 0.5)), "-", "-"],
    ["Circle, clockwise", ms(sfa("down", -0.5)), "-", "-"],
    ["Turn in place, left / right", f"{ms(sf('turn', 'uniform', turn=0.5))} / {ms(sf('turn', 'uniform', turn=-0.5))}",
     "-", "-"],
], [1.9 * inch, 1.7 * inch, 1.7 * inch, 1.6 * inch],
    cap="No-training baseline: fall wind speed, mean ± SD over 5 seeds, corrected drag, arms down.")

para("3.14 Data recorded for every run", h2)
para("All in <font face='Courier'>runs/suite_v3/</font>, one file per run, named by case, wind condition, angle, "
     "waist pitch, arm pose and seed (for example <font face='Courier'>walk_dryden_a+90_w+0_s3</font>, "
     "<font face='Courier'>circle_uniform_cw_up_s2</font>):")
table([
    ["File", "Rate", "Contents"],
    ["logs/&lt;id&gt;.csv.gz", "50 Hz", "Wind (mean, instantaneous at 1 m, angle to the heading); drag (along the wind, "
     "x/y/z, robot frame forward/left, legs/arms/torso-head); roll, pitch, lean, lean downwind; heading and heading "
     "error; position, height, velocity, yaw rate; drift (downwind, from start, within the level, path cross- and "
     "along-track error, circle radial error); CoP and XCoM margins."],
    ["parts/&lt;id&gt;.npz", "50 Hz", "Drag force on each of the 36 body parts (time × part × 3), with part names "
     "and groups (shielding included)."],
    ["hf/&lt;id&gt;.npz", "500 Hz", "Foot contact forces (left, right); CoP position and margin; XCoM margin; "
     "center-of-mass position; both feet's positions; all 12 leg joint angles and torques; heading; wind."],
    ["strides/&lt;id&gt;.csv", "per stride", "Stride, stance and swing time, duty factor, stride and step length, "
     "step width, foot clearance, foot placement (forward, outward, downwind of the center of mass), peak force, "
     "rhythm break."],
    ["summary.csv", "per run", "Case, seed, drag model, fell, fall time, fall level, last completed level, fall "
     "onset time, wind speed (mean and instantaneous) and wind angle at onset, stride count, rhythm breaks."],
    ["drag_model.json, statue.csv", "", "Drag coefficients per pose and angle (raw and corrected), calibration "
     "factors; tipping validation."],
    ["tables/", "", "baseline.csv, falls_table.csv (fall speed by case), levels.csv (per run and wind level), "
     "gusts.csv (every gust event), drag_correction.csv (corrected vs raw drag per case)."],
], [1.3 * inch, 0.65 * inch, PAGE_W - 1.95 * inch], cap="Suite data files.", align_right_from=99)

# ============================================================================ discussion
para("4. Limitations", h1)
bullets([
    "<b>Policy not trained for wind:</b> the results describe the pretrained policy's passive tolerance, not "
    "what a wind-aware controller could do.",
    "<b>Model mismatch:</b> the policy was trained on the 12-joint model. The 29-joint model with a locked upper "
    "body has the same rigid upper body but slightly different mass and inertia (35.1 kg against 32.1 kg).",
    "<b>Drag model:</b> Sections 1-2 use the raw drag model, which over-estimates the wind force (1.7 times "
    "head-on, 3.4 times side-on); their wind speeds are pessimistic. Section 3 uses the corrected model: its "
    "shielding is computed in the standing posture (leg motion while walking is ignored), its overall level is "
    "calibrated to a textbook drag coefficient of 1.15 rather than measured, and drag still uses fitted ellipsoids "
    "rather than the exact surface. Real fall speeds could differ by roughly ±10% (C<sub>d</sub> 1.0-1.3).",
    "<b>No motor torque limits:</b> the model's leg actuators are not torque-limited, and the hips reach about "
    "180 N·m just before side-wind falls (Section 3.6). A real G1 may saturate earlier, so real fall speeds could "
    "be lower.",
    "<b>Wind model:</b> Sections 1-2 use a uniform, steady wind. The Dryden gusts in Section 3 are horizontal "
    "and the same at every height and body part (no spatial variation across the robot, no vertical gusts); "
    "there is no vortex shedding and no ground effect.",
    "<b>Turn direction:</b> Section 2 uses counter-clockwise circles only. Section 2.6 and 3.7 show the left-right "
    "differences there come from the turn. The foot-placement and step-width curves against direction also mix "
    "left and right feet, which causes the zig-zag between neighbouring 30° bins.",
    "<b>Run-to-run variation:</b> Sections 1-2 are single runs per pose. Seeded repeats (Section 3) show fall "
    "speeds vary by up to ±2 m/s for side winds and circles, so single-run differences of that size are not "
    "meaningful.",
    "<b>Heading control:</b> the heading controller in Section 3 is a simple proportional loop on the policy's turn "
    "command; at +45° in uniform wind it lost the heading before the fall.",
    "<b>Leaning:</b> the waist was locked at each lean angle; the policy was trained with an upright torso and "
    "never saw a lean, so a trained policy may use lean differently.",
    "<b>Default ground contact:</b> MuJoCo's default ground friction and contact settings were used, unchanged.",
])

para("5. Next steps", h1)
bullets([
    "<b>1. Done: drag corrected</b> (Section 3.2) and every experiment rerun with it (runs/suite_v3).",
    "<b>2. Use the same drag model in training.</b> The GPU training environment (MuJoCo Playground, MJX) must "
    "apply the same shielded, calibrated per-part drag, or a trained policy will be tuned to a different wind "
    "force than the baseline was measured with. The shielding tables (runs/shield/*.npz) are plain arrays and "
    "port directly.",
    "<b>3. Baseline to beat:</b> Table 16 and runs/suite_v3/tables/baseline.csv, especially the gusty cases and "
    "wind from the left (Section 3.6). Evaluate a trained policy with the same protocol, levels and seeds.",
    "<b>4. Training signals:</b> the XCoM margin (Section 3.11) as a reward term or early-termination signal; "
    "randomise wind direction, speed, profile and Dryden gusts during training.",
    "<b>5. Let the policy lean:</b> forward lean into the wind raised tolerance by 18-25% (Section 3.8); give a "
    "trained policy the waist pitch, or reward a lean into the wind.",
])

para("6. Reproducing the results", h1)
para("Everything is in <font face='Courier'>C:\\Users\\Owner\\Humanoidinwind</font>, using the Python 3.12 "
     "environment in <font face='Courier'>.venv</font>.")
story.append(Paragraph(
    "python wind_circle_experiment.py --arms all --step 0.5<br/>"
    "python gait_analysis.py runs/wind_circle bent down out up<br/>"
    "python wind_circle_experiment.py --arms down --view --out runs/wind_circle_view<br/>"
    "python circle_unitree.py --wind --arms down<br/>"
    "python wind_circle_experiment.py --arms all --step 0.5 --turn -0.5 --out runs/wind_circle_cw<br/>"
    "python compare_turn_direction.py<br/>"
    "python wind_suite.py --workers 14 --drag raw --out runs/suite_v2 &nbsp;# raw drag; then<br/>"
    "python wind_suite_analysis.py --suite runs/suite_v2 --compare \"\"<br/>"
    "python wind_suite.py --workers 14 --out runs/suite_v3 &nbsp;&nbsp;# corrected drag, ~92 min; then<br/>"
    "python wind_suite_analysis.py &nbsp;&nbsp;# runs/suite_v3, compared with runs/suite_v2<br/>"
    "python report/render_figures.py &amp;&amp; python report/drag_figure.py &amp;&amp; python report/compute_stats.py "
    "&amp;&amp; python report/build_report.py",
    code))
table([
    ["File", "Contents"],
    ["circle_unitree.py", "Loads the 29-joint G1 with locked upper body and per-shape drag; runs Unitree's "
                          "pretrained policy (circle walking, optional wind ramp and viewer)."],
    ["wind.py", "Wind model, per-shape drag setup, per-part force measurement and arrow drawing."],
    ["wind_circle_experiment.py", "The circle-per-wind-speed experiment, recording and plots."],
    ["gait_analysis.py", "Footfall detection and per-stride gait measures; gait plots."],
    ["runs/wind_circle/&lt;pose&gt;/samples.csv", "50 Hz: wind, heading, drag (total, by group, robot frame), lean, "
                                                   "velocities, position, foot contacts."],
    ["runs/wind_circle/&lt;pose&gt;/gait_500hz.csv.gz", "500 Hz: foot contact forces, foot and center-of-mass "
                                                         "positions, leg joint angles and torques."],
    ["runs/wind_circle/&lt;pose&gt;/laps.csv", "One row per lap: wind speed, lap time, drag and lean statistics, "
                                                "fitted circle radius and drift."],
    ["runs/wind_circle/&lt;pose&gt;/strides.csv", "One row per stride with every gait measure in Section 1.4."],
    ["runs/wind_circle_cw/", "Same as runs/wind_circle, walking clockwise."],
    ["compare_turn_direction.py, runs/turn_direction/", "Counter-clockwise against clockwise comparison."],
    ["wind_field.py", "Log profile, Dryden (and older Ornstein-Uhlenbeck) gusts, per-part drag applied as an "
                      "external force; CoP and XCoM margins."],
    ["wind_suite.py", "Pre-training suite: stand / turn / walk / circle / lean cases, wind conditions, seeds; "
                      "statue validation."],
    ["wind_suite_analysis.py", "Suite tables and plots."],
    ["shield.py, runs/shield/", "Drag correction: per-part visible fraction against wind angle and calibration "
                                "factor, one table per arm pose and waist lean."],
    ["runs/suite_v3/", "The suite in Section 3 (corrected drag): per-run logs at 50 Hz, 500 Hz and per stride, "
                       "summary.csv, statue.csv, drag_model.json, tables/ (incl. baseline.csv) and plots/ "
                       "(file list in Section 3.14)."],
    ["runs/suite_v2/", "The same suite with the raw drag model (arms down only), for comparison."],
    ["runs/suite/", "Earlier suite (Ornstein-Uhlenbeck gusts, no turning or lean cases), superseded by suite_v2."],
    ["report/stats.json", "Every number quoted in this report, computed from the files above."],
], [2.3 * inch, PAGE_W - 2.3 * inch], cap="Code and data.")

# ============================================================================ project reference
story.append(PageBreak())
para("Appendix A: project reference", h1)
para("A compact reference for continuing this work, including with an AI assistant. Everything below matches "
     "the code as of this report.")
para("Environment", h2)
bullets([
    "Project folder <font face='Courier'>C:\\Users\\Owner\\Humanoidinwind</font>; Python 3.12 virtual "
    "environment <font face='Courier'>.venv</font> (run scripts with "
    "<font face='Courier'>.venv\\Scripts\\python.exe</font> from the project folder). Windows 11, CPU only, 16 "
    "logical cores.",
    "Packages: MuJoCo 4.0.1, PyTorch 2.15 (CPU), Gymnasium 1.4, Stable-Baselines3 2.9.2, pandas, matplotlib, "
    "reportlab, pypdfium2.",
    "Robot models: <font face='Courier'>unitree_rl_gym/resources/robots/g1_description/g1_29dof.xml</font> "
    "(used) and <font face='Courier'>g1_12dof.xml</font>; policy "
    "<font face='Courier'>unitree_rl_gym/deploy/pre_train/g1/motion.pt</font>; config "
    "<font face='Courier'>unitree_rl_gym/deploy/deploy_mujoco/configs/g1.yaml</font>. "
    "<font face='Courier'>menagerie/unitree_g1</font> is DeepMind's G1, used only by the abandoned training code.",
    "The user's direction: <b>no reinforcement learning training yet</b>; collect data on how wind affects the "
    "pretrained gait first.",
])
para("Conventions", h2)
bullets([
    "Wind always blows toward world +y (so it comes from world -y); horizontal.",
    "<i>Wind from</i> angle, relative to the robot's heading: 0° = headwind, +90° = from its left, -90° = from "
    "its right, ±180° = tailwind. Heading frame: forward, left.",
    "Turn rate +0.5 rad/s = counter-clockwise (left turn); -0.5 = clockwise. Circle radius = speed / turn rate "
    "(1 m).",
    "Fall: pelvis below 0.5 m. Fall onset: first moment in the final lap or level with lean from vertical over "
    "20°. Foot contact: normal force over 15 N, with 20 ms debounce.",
    "Log profile wind speeds are quoted at z<sub>ref</sub> = 1 m.",
])
para("Model and controller parameters", h2)
bullets([
    "Physics step 2 ms; policy at 50 Hz (10 physics steps per action); gait clock period 0.8 s; action scale "
    "0.25 rad around the default leg angles [-0.1, 0, 0, 0.3, -0.2, 0] per leg (hip pitch, roll, yaw, knee, "
    "ankle pitch, roll).",
    "Leg PD gains kp [100, 100, 100, 150, 40, 40], kd [2, 2, 2, 4, 2, 2]; leg joint armature 0.01, damping "
    "0.001, friction loss 0.1 (copied from the 12-joint model).",
    "Policy observation (47): angular velocity × 0.25, gravity direction, command × [2, 2, 0.25] "
    "(forward, sideways, turn), leg joint offsets, leg joint velocities × 0.05, previous action, sin/cos of the "
    "gait clock.",
    "Upper body: 3 waist and 14 arm joints removed and baked in at the arm pose (circle_unitree.ARM_POSES; "
    "left arm shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw: down = [0.2, 0.2, 0, 1.28, 0, 0, 0], "
    "bent = all 0, out = [0, 1.5, 0, 1.28, 0, 0, 0], up = [-2.8, 0.2, 0, 1.28, 0, 0, 0]; right arm mirrored).",
    "Drag: MuJoCo ellipsoid fluid model on every visual mesh (36 parts, 30 bodies); air density 1.225 "
    "kg/m<super>3</super>, viscosity 1.8×10<super>-5</super> Pa·s. Per-part forces are measured by isolating each "
    "part in a scratch copy of the model (wind.py, wind_field.py). Correction (shield.py, "
    "WindField(shield=shield.get(arms, waist_deg))): each part's geom_fluid drag coefficients (entries 1-5) are "
    "multiplied by calibration factor × visible fraction at the current wind angle relative to the pelvis yaw, "
    "updated before every physics step. wind.WindRamp (viewer, Sections 1-2) still uses the raw model.",
    "Gusts: Dryden (MIL-HDBK-1797 low altitude, horizontal), L<sub>u</sub> 23.1 m, L<sub>v</sub> 11.5 m, "
    "σ = 0.196 × mean wind, advected at the mean wind speed (wind_field.WindField, gust_model='dryden'). Heading "
    "controller: turn command = clip(1.5 × heading error, ±0.8 rad/s). Waist lean: build_model(waist_pitch=rad), "
    "positive = forward.",
])
para("Main data columns", h2)
bullets([
    "<b>Suite logs (runs/suite_v3/logs, 50 Hz):</b> t, phase, level, wind_mean, wind_ref, wind_from_deg, "
    "heading_deg, heading_err_deg, turned_deg, x, y, height, vx, vy, v_fwd, v_left, yaw_rate, roll_deg, "
    "pitch_deg, lean_deg, lean_downwind_deg, drag_along, drag_x/y/z, drag_fwd, drag_left, "
    "drag_legs/arms/torso_head, drift_downwind, drift_from_start, drift_in_level, path_cross_err, "
    "path_along_err, circle_radial_err, cop_margin, xcom_margin.",
    "<b>Suite 500 Hz (runs/suite_v3/hf/&lt;id&gt;.npz):</b> t, level, wind_mean, wind_ref, yaw, lforce, rforce, "
    "cop_x, cop_y, cop_margin, xcom_margin, com_x/y/z, lfoot_x/y/z, rfoot_x/y/z, q_&lt;leg joint&gt;, "
    "tau_&lt;leg joint&gt; (12 each). Per-part drag: runs/suite_v3/parts/&lt;id&gt;.npz (t, forces, names, groups).",
    "<b>Circle samples (runs/wind_circle*/&lt;pose&gt;/samples.csv, 50 Hz):</b> t, phase, lap, wind_speed, "
    "wind_from_deg, heading_deg, turned_deg, x, y, height, drag_along_wind, drag_x/y/z, drag_fwd, drag_left, "
    "drag groups, lean_deg, lean_downwind_deg, roll_deg, pitch_deg, v_fwd, v_left, yaw_rate, cmd_speed, "
    "cmd_turn, contact_left, contact_right.",
    "<b>Strides (strides.csv):</b> foot, lap, lap_completed, t, wind_speed, wind_from_deg, stride_time, "
    "stance_time, swing_time, duty_factor, double_support, stride_length, step_length, step_width, "
    "clearance_cm, place_fwd, place_out, place_downwind, clock_phase_td, peak_force, peak_tau_* (hip pitch, hip "
    "roll, knee, ankle pitch, ankle roll).",
])
para("Known issues and history", h2)
bullets([
    "The raw drag model over-estimated the wind force (no shielding); it was corrected (Section 3.2). "
    "Sections 1-2 and runs/suite_v2 use the raw model, Section 3 and runs/suite_v3 the corrected one.",
    "Our own PPO policy (g1_env.py, train.py, runs/g1_ppo) learned to shuffle and was abandoned (Appendix B); "
    "live_view.py and view.py belong to it.",
    "The policy keeps stepping with a zero command; it cannot stand still. Without the policy, its PD gains are "
    "too soft to hold the robot up, which is why the tipping check uses a fully rigid statue.",
    "MuJoCo's orthographic camera setting was ignored by the offscreen renderer; silhouettes are computed by "
    "rasterising mesh triangles instead.",
    "PowerShell mangles quotes in inline <font face='Courier'>python -c</font> commands; put scripts in files.",
])

para("Appendix B: our own walking policy (not used)", h1)
para("Before switching to Unitree's policy, a walking policy for the 29-joint G1 was trained from scratch with "
     "PPO (Stable-Baselines3), rewarded for tracking a speed and turn command and staying upright. By 11M steps it "
     "tracked the command closely (0.53 m/s and 0.51 rad/s against 0.5 and 0.5), but it did so by vibrating its "
     "feet: about 11 touchdowns per second with joint movements of about 0.19 rad, against about 2.5 per second "
     "for Unitree's policy. The reward never required proper steps, so the policy found a shuffle easier. The run "
     "stopped at 17M of 30M steps and was abandoned in favour of Unitree's pretrained policy, which uses a gait "
     "clock and step-shaping rewards in training.")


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
print(OUT)
