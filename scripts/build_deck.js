// Builds the Swish5e results deck from the figures in the repo.
//   node build_deck.js <repo> <output.pptx>
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const repo = process.argv[2];
const output = process.argv[3];
const R = (p) => path.join(repo, p);

const NAVY = "14233F";
const ORANGE = "F47230";
const BLUE = "257DE0";
const INK = "191919";
const MUTED = "666666";
const CREAM = "FAF6EF";
const WHITE = "FFFFFF";
const HEAD = "Arial";
const BODY = "Calibri";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "Swish5e";
pres.theme = { headFontFace: HEAD, bodyFontFace: BODY };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: WHITE },
  objects: [
    { rect: { x: 0, y: 7.1, w: 13.33, h: 0.4, fill: { color: CREAM } } },
    {
      text: {
        text: "Swish5e  ·  16-709",
        options: { x: 0.6, y: 7.13, w: 6, h: 0.34, fontFace: BODY, fontSize: 11, color: MUTED, margin: 0 },
      },
    },
  ],
  slideNumber: { x: 12.2, y: 7.13, w: 0.6, h: 0.34, fontFace: BODY, fontSize: 11, color: MUTED, align: "right" },
});

function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

// Places an image inside a box, keeping its shape, centred.
function fit(slide, file, x, y, w, h) {
  const s = pngSize(file);
  const scale = Math.min(w / s.w, h / s.h);
  const iw = s.w * scale, ih = s.h * scale;
  slide.addImage({ path: file, x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih });
}

// Embeds a video in a box, keeping its shape, with a still as the poster.
function video(slide, file, still, x, y, w, h) {
  const s = pngSize(still);
  const scale = Math.min(w / s.w, h / s.h);
  const iw = s.w * scale, ih = s.h * scale;
  slide.addMedia({
    type: "video", path: file, x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih,
    cover: "image/png;base64," + fs.readFileSync(still).toString("base64"),
  });
}

function content(title, notes) {
  const slide = pres.addSlide({ masterName: "CONTENT" });
  slide.addText(title, {
    x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontFace: HEAD, fontSize: 28, bold: true,
    color: NAVY, margin: 0, valign: "middle", isTextBox: true,
  });
  if (notes) slide.addNotes(notes);
  return slide;
}

function bullets(slide, items, x, y, w, h, size = 18) {
  slide.addText(
    items.map((t, i) => ({
      text: t,
      options: { bullet: true, breakLine: i < items.length - 1, paraSpaceAfter: 10 },
    })),
    { x, y, w, h, fontFace: BODY, fontSize: size, color: INK, valign: "top", margin: 0, isTextBox: true },
  );
}

function stat(slide, value, label, x, y, w, color) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h: 2.0, fill: { color: CREAM }, line: { color: CREAM }, rectRadius: 0.12,
  });
  slide.addText(value, {
    x, y: y + 0.15, w, h: 1.1, fontFace: HEAD, fontSize: 54, bold: true, color,
    align: "center", valign: "middle", margin: 0, isTextBox: true,
  });
  slide.addText(label, {
    x: x + 0.2, y: y + 1.25, w: w - 0.4, h: 0.6, fontFace: BODY, fontSize: 15, color: MUTED,
    align: "center", valign: "top", margin: 0, isTextBox: true,
  });
}

function caption(slide, text, x, y, w) {
  slide.addText(text, {
    x, y, w, h: 0.5, fontFace: BODY, fontSize: 13, italic: true, color: MUTED,
    margin: 0, valign: "top", isTextBox: true,
  });
}

const have = (p) => fs.existsSync(R(p));
// QA: ONLY=<n> builds a deck with just slide block n.
const want = (n) => !process.env.ONLY || Number(process.env.ONLY) === n;

// 1. Title -------------------------------------------------------------
if (want(1)) {
  const slide = pres.addSlide();
  slide.background = { color: NAVY };
  fit(slide, R("results/dr20_hard/grid_frame_150.png"), 6.4, 0, 6.93, 7.5);
  slide.addShape(pres.shapes.RECTANGLE, { x: 0, y: 0, w: 6.9, h: 7.5, fill: { color: NAVY }, line: { color: NAVY } });
  slide.addText("Swish5e", {
    x: 0.7, y: 2.0, w: 6, h: 1.2, fontFace: HEAD, fontSize: 60, bold: true, color: WHITE, margin: 0, isTextBox: true,
  });
  slide.addText("Residual reinforcement learning for a UR5e that shoots a basketball", {
    x: 0.7, y: 3.25, w: 5.6, h: 1.1, fontFace: BODY, fontSize: 24, color: "F9AE8A", margin: 0, valign: "top", isTextBox: true,
  });
  slide.addText("Edmond Wang and Eric Hu  ·  16-709", {
    x: 0.7, y: 5.6, w: 5.6, h: 0.5, fontFace: BODY, fontSize: 16, color: "CADCFC", margin: 0, isTextBox: true,
  });
  slide.addNotes("Draft deck generated from the results in the Swish5e repo (share/ and results/dr20_hard). All numbers come from simulation, one training seed.");
}

// 2. Problem ------------------------------------------------------------
if (want(2)) {
  const slide = content("A physics model gets the shot nearly right, and nearly right misses", "The scripted baseline: projectile motion gives the release velocity, a Jacobian-based plan gives the joint swing (0.2 s hold, 0.4 s swing, 50 degree launch). It is calibrated at nominal motor gains. Numbers on the right are from the hardest setting (results/dr20_hard): 2,048 shots across the training distribution.");
  bullets(slide, [
    "Task: a UR5e throws a mini basketball into a hoop, in MuJoCo.",
    "Baseline: projectile motion picks the release velocity; a scripted swing delivers it.",
    "The model leaves things out: air drag, wind, the ball's weight, and motors that do not track the swing exactly.",
    "The rim leaves about 7 cm of clearance, so a small error at release is a miss.",
  ], 0.6, 1.6, 6.3, 3.6);
  stat(slide, "5.5%", "baseline make rate once those effects are on", 0.6, 4.85, 3.0, BLUE);
  if (have("share/08_one_shot_ball_flight.png")) {
    fit(slide, R("share/08_one_shot_ball_flight.png"), 7.2, 1.5, 5.6, 4.6);
    caption(slide, "One shot, ball positions overlaid: baseline (left) and policy (right), from the earlier straight-on setting.", 7.2, 6.2, 5.6);
  }
}

// 3. Method -------------------------------------------------------------
if (want(3)) {
  const slide = content("Method: keep the physics swing, learn the correction", "Residual PPO. The policy runs at 50 Hz and adds a joint offset (up to 0.5 rad per joint in the final run, 0.3 rad in the earlier runs) to four joints of the scripted swing. Observations: hoop position relative to the base, shot angle, joint positions and velocities, phase of the swing, whether the ball is released, last action, and in the final run the wind and the ball's drag. The critic also sees the ball's position and velocity.");
  fit(slide, R("share/01_method.png"), 0.6, 1.45, 7.6, 5.3);
  bullets(slide, [
    "The scripted swing does most of the work; the policy only corrects it.",
    "Closed loop at 50 Hz on four joints, reading joint state throughout the swing.",
    "Reward: +10 for a make, minus the miss distance, small penalty on the size of the correction.",
    "PPO (RSL-RL) on MuJoCo Playground with MuJoCo Warp.",
  ], 8.5, 1.6, 4.3, 5.0, 16);
}

// 4. Variations ---------------------------------------------------------
if (want(4)) {
  const slide = content("Every shot is different", "Sampled independently for each shot in each parallel environment. Robot position is uniform over the half court in front of the rim (court at the mini hoop's scale, 0.48 of FIBA size: free-throw line 2.03 m, three-point line 3.24 m from the rim). Wind is horizontal, uniform speed up to 3 m/s. Ball weight only acts through air drag. Motor gains scale each joint's position and damping gain independently. Ball size is not varied.");
  fit(slide, R("results/dr20_hard/variations.png"), 0.6, 1.4, 8.6, 5.5);
  bullets(slide, [
    "Position: 1 m to 7 m from the rim, up to 90° off straight on.",
    "Rim height: 0.9 to 1.5 m.",
    "Air drag on every shot, wind up to 3 m/s.",
    "Ball weight ±30%.",
    "Motor gains ±20%, which the policy cannot see.",
  ], 9.5, 1.7, 3.4, 5.0, 16);
}

// 5. Training at scale --------------------------------------------------
if (want(5)) {
  const slide = content("Training: 4,096 robots shooting in parallel", "The embedded video is share/video_training_grid_policy.mp4 (trained policy). share/video_training_grid.mp4 is the same grid with exploration noise, which is what the start of training looks like. 3,000 PPO iterations x 4,096 environments x 32 steps = about 393 million control steps, roughly 70 minutes on one GPU.");
  video(slide, R("share/video_training_grid_policy.mp4"), R("results/dr20_hard/grid_frame_150.png"), 0.6, 1.45, 8.3, 4.7);
  caption(slide, "Video (click to play): each court is one environment, shown with the trained policy.", 0.6, 6.25, 8.3);
  stat(slide, "4,096", "environments in parallel", 9.3, 1.45, 3.4, NAVY);
  stat(slide, "~70 min", "3,000 iterations on one GPU", 9.3, 3.7, 3.4, NAVY);
}

// 6. Headline -----------------------------------------------------------
if (want(6)) {
  const slide = content("Result: from 5.5% to 93.7% on the hardest setting", "results/dr20_hard: 2,048 shots drawn from the training distribution with a held-out seed. Half court, air drag, wind up to 3 m/s, ball weight +-30%, motor gains +-20%, rim height 0.9-1.5 m. One training seed.");
  stat(slide, "5.5%", "calibrated physics baseline", 0.6, 1.6, 3.6, BLUE);
  stat(slide, "93.7%", "baseline + residual PPO", 0.6, 3.9, 3.6, ORANGE);
  if (have("results/dr20_hard/training_curve.png")) {
    fit(slide, R("results/dr20_hard/training_curve.png"), 4.6, 1.45, 8.2, 5.0);
  } else if (have("results/dr20_hard/court_map.png")) {
    fit(slide, R("results/dr20_hard/court_map.png"), 4.6, 1.45, 8.2, 5.0);
  }
  caption(slide, "2,048 held-out shots across the whole training distribution; one training seed.", 0.6, 6.2, 12);
}

// 7. Court map ----------------------------------------------------------
if (want(7) && have("results/dr20_hard/court_map.png")) {
  const slide = content("Make rate by where the robot stands", "Each cell is 0.6 m square; 8,192 shots per controller, grouped by the robot's position on the court. Same conditions as the headline result.");
  fit(slide, R("results/dr20_hard/court_map.png"), 0.6, 1.4, 12.1, 5.5);
}

// 8. Distance -----------------------------------------------------------
if (want(8)) {
  const slide = content("By distance: strong to 5 m, falling off toward the halfway line", "1,024 shots per point, shot angle random within +-75 degrees. Policy: 98% at 1.5 m, 99% at the free-throw line (2.03 m), 98% at the three-point line (3.24 m), 93% at 4.75 m, 85% at 5.5 m, 74% at 6.25 m, 58% at 7 m. Baseline: 12% at 1.5 m down to 1% at 7 m.");
  fit(slide, R("share/10_hard_make_rate_by_distance.png"), 0.6, 1.4, 8.6, 5.5);
  bullets(slide, [
    "Free throw (2.03 m): 99%.",
    "Three-point line (3.24 m): 98%.",
    "7 m, near the halfway line: 58%.",
    "Baseline never exceeds 12%.",
  ], 9.5, 1.9, 3.4, 4.0, 17);
}

// 9. Angle --------------------------------------------------------------
if (want(9)) {
  const slide = content("By angle: flat out to 60°, harder from the corners", "1,024 shots per point, distance random from 1.5 to 6 m. Policy: 96% straight on, 95% at +-45, 92-94% at +-60, 88-90% at +-75, 78-85% at +-90 degrees (level with the backboard). Baseline about 4% at every angle.");
  fit(slide, R("share/09_hard_make_rate_by_angle.png"), 0.6, 1.4, 8.6, 5.5);
  bullets(slide, [
    "Straight on: 96%.",
    "±60°: 92 to 94%.",
    "±90° (corner, level with the backboard): 78 to 85%.",
    "Baseline about 4% at every angle.",
  ], 9.5, 1.9, 3.4, 4.0, 17);
}

// 10. Shot clip -----------------------------------------------------------
if (want(10) && have("results/dr20_hard/shots_frame.png")) {
  const slide = content("Side by side: the same shots, baseline and policy", "The embedded video is share/video_hard_shots.mp4. Same hoop positions, wind and gains for both controllers.");
  video(slide, R("share/video_hard_shots.mp4"), R("results/dr20_hard/shots_frame.png"), 0.6, 1.45, 12.1, 4.9);
  caption(slide, "Video (click to play): six shots, each under identical conditions for both controllers. Baseline 0 of 6, policy 5 of 6.", 0.6, 6.45, 12);
}

// 10b. Live demo
if (want(14)) {
  const slide = content("Live demo", "Run from the repo root after `make setup`. On macOS the viewer needs mjpython; on Linux use .venv/bin/python. Each shot runs twice under identical conditions: scripted baseline first, then the policy. The terminal prints distance, rim height, wind and the outcome. Flags: --speed=0.6 (default, slower than real time), --policy_only, --seed=N to pick different shots. In a headless check of seeds 0-7 the baseline made 0 of 8 and the policy 7 of 8.");
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 1.7, w: 12.1, h: 1.1, fill: { color: NAVY }, line: { color: NAVY }, rectRadius: 0.08 });
  slide.addText(".venv/bin/mjpython scripts/demo.py", {
    x: 0.9, y: 1.7, w: 11.5, h: 1.1, fontFace: "Courier New", fontSize: 26, color: WHITE, valign: "middle", margin: 0, isTextBox: true,
  });
  bullets(slide, [
    "The robot shoots from a new random spot each time, with new rim height, wind, ball weight and motor gains.",
    "Each shot is played twice under identical conditions: the physics baseline, then baseline plus the learned correction.",
    "The terminal shows the conditions and make or miss for each.",
    "Weights are in the repo: checkpoints/dr20_hard.pt.",
  ], 0.6, 3.2, 12.1, 3.5, 18);
}

// 11. Earlier setting ------------------------------------------------------
if (want(11)) {
  const slide = content("The first experiment: motor gains alone break the baseline", "Earlier, easier setting (results/dr20_v2): straight-on shots from 1.5-2.5 m, no air. Baseline 96.2 / 31.0 / 17.8 / 11.5% and policy 100.0 / 100.0 / 99.2 / 90.1% at gain randomization none / +-10 / +-20 / +-30%. Policy trained at +-20%. 1,024 shots per point.");
  fit(slide, R("share/03_robustness_to_gains.png"), 0.6, 1.4, 8.6, 5.5);
  bullets(slide, [
    "Straight-on shots, 1.5 to 2.5 m, no air.",
    "With exact gains the baseline makes 96%.",
    "At ±20% gains it drops to 18%; the policy holds 99%.",
    "This is why the harder setting was needed: the task was too easy for the policy.",
  ], 9.5, 1.9, 3.4, 4.5, 16);
}

// 12. Limitations -----------------------------------------------------------
if (want(12)) {
  const slide = content("Limits and next steps", "Joint speeds: about 4.7 rad/s at free-throw distance and about 6 rad/s at three-point distance in the earlier runs, against a real UR5e limit of about 3.1 rad/s. Two other runs (no air, drag only) were started for comparison but were interrupted by cluster preemption and are not reported.");
  const col = (x, head, items) => {
    slide.addText(head, { x, y: 1.6, w: 5.8, h: 0.5, fontFace: HEAD, fontSize: 18, bold: true, color: ORANGE, margin: 0, isTextBox: true });
    bullets(slide, items, x, 2.25, 5.8, 4.5, 16);
  };
  col(0.6, "Limits", [
    "Simulation only; nothing has run on a real arm.",
    "The swing needs joint speeds of about 5 to 6 rad/s at medium range, above a real UR5e's limit of about 3.1 rad/s.",
    "The policy is told the wind and the ball's drag; a real system would have to measure or estimate them.",
    "One training seed per result.",
    "Ball size is fixed; ball weight only changes how the air slows it.",
  ]);
  col(6.9, "Next steps", [
    "More seeds; the two ablations (no air, drag only) are training now.",
    "Long shots and corners: a wider correction range or a longer swing.",
    "Hide the wind from the policy and see how much it loses.",
    "Respect the real joint speed limits, then try the real arm.",
  ]);
}

// 13. Assets -----------------------------------------------------------------
if (want(13)) {
  const slide = content("For Eric: what is in share/", "Working slide, delete before presenting.");
  const rows = [
    ["File", "What it is"],
    ["video_training_grid.mp4", "48 courts with exploration noise, camera pulling back"],
    ["video_training_grid_policy.mp4", "Same grid with the trained hard-setting policy"],
    ["video_hard_shots.mp4", "Baseline and policy side by side, hard setting (if present)"],
    ["video_free_throws.mp4, video_three_pointers.mp4, video_mixed_distances.mp4", "Earlier straight-on setting, baseline and policy side by side"],
    ["09 to 13 figures", "Hard setting: by angle, by distance, variations, court map, training curve"],
    ["01 to 08 figures", "Method diagram and the earlier straight-on results"],
  ];
  slide.addTable(
    rows.map((r, i) => r.map((t) => ({
      text: t,
      options: { bold: i === 0, color: i === 0 ? WHITE : INK, fill: { color: i === 0 ? NAVY : (i % 2 ? WHITE : CREAM) } },
    }))),
    { x: 0.6, y: 1.5, w: 12.1, colW: [5.2, 6.9], fontFace: BODY, fontSize: 14, border: { type: "solid", color: "DDDDDD", pt: 0.75 }, margin: 0.08 },
  );
}

pres.writeFile({ fileName: output }).then(() => console.log("wrote " + output));
