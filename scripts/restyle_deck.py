"""Rebuilds our slides inside the shared deck with less text and larger visuals.

  uv run --with python-pptx python scripts/restyle_deck.py Ball.pptx out.pptx

A slide on the baseline alone is added as slide 3. Our slides (2-12 and 19 in
the output) are cleared and laid out again from `share/slides/`. The Gazebo
slides (13-18 in the output) keep their
layout; only typos, footers and duplicated notes are fixed there. Speaker
notes are kept, so the detail taken off the slides is still in the deck.
"""

import re
import sys

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.enum.text import MSO_ANCHOR
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches
from pptx.util import Pt

NAVY = RGBColor(0x14, 0x23, 0x3F)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x66, 0x66, 0x66)
CREAM = RGBColor(0xFA, 0xF6, 0xEF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"
LEFT, RIGHT = 0.45, 9.55  # Slide is 10 x 5.625 in.
FIGURES = "share/slides/"


def clear(slide) -> None:
  """Removes everything but the slide-number placeholder."""
  for shape in list(slide.shapes):
    if shape.is_placeholder:
      continue
    shape._element.getparent().remove(shape._element)  # pylint: disable=protected-access


def text(slide, x, y, w, h, content, size, color=INK, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, font=FONT, spacing=None):
  """Adds a text box; `content` is one string or a list of paragraphs."""
  box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
  frame = box.text_frame
  frame.word_wrap = True
  frame.vertical_anchor = anchor
  for side in ("left", "right", "top", "bottom"):
    setattr(frame, f"margin_{side}", 0)
  lines = content if isinstance(content, list) else [content]
  for index, line in enumerate(lines):
    paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
    paragraph.alignment = align
    if spacing is not None:
      paragraph.space_after = Pt(spacing)
    run = paragraph.add_run()
    run.text = line
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
  return box


def title(slide, content) -> None:
  text(slide, LEFT, 0.3, RIGHT - LEFT, 0.6, content, 24, NAVY, bold=True,
       anchor=MSO_ANCHOR.MIDDLE)


def card(slide, x, y, w, h, fill=CREAM):
  shape = slide.shapes.add_shape(
      MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
  )
  shape.adjustments[0] = 0.08
  shape.fill.solid()
  shape.fill.fore_color.rgb = fill
  shape.line.fill.background()
  shape.shadow.inherit = False
  return shape


def chip(slide, x, y, w, h, value, label, color=NAVY, value_size=30):
  """A card with one large value and a short label under it."""
  card(slide, x, y, w, h)
  text(slide, x, y + 0.08 * h, w, 0.55 * h, value, value_size, color, bold=True,
       align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
  text(slide, x + 0.1, y + 0.62 * h, w - 0.2, 0.34 * h, label, 12, MUTED,
       align=PP_ALIGN.CENTER)


def picture(slide, path, x, y, w, h) -> None:
  """Places an image inside a box, keeping its shape, centred."""
  with Image.open(path) as image:
    scale = min(w / image.width, h / image.height)
    iw, ih = image.width * scale, image.height * scale
  slide.shapes.add_picture(
      path, Inches(x + (w - iw) / 2), Inches(y + (h - ih) / 2), Inches(iw),
      Inches(ih),
  )


def stat_column(slide, stats, x=6.95, w=2.6, top=1.15, bottom=5.05) -> None:
  """Chips stacked down the right side of a chart."""
  gap = 0.15
  h = (bottom - top - gap * (len(stats) - 1)) / len(stats)
  for index, (value, label, color) in enumerate(stats):
    chip(slide, x, top + index * (h + gap), w, h, value, label, color)


def problem(slide) -> None:
  clear(slide)
  title(slide, "Physics alone is not enough")
  text(slide, LEFT, 1.35, 4.1, 1.5, "5.5%", 88, BLUE, bold=True,
       anchor=MSO_ANCHOR.MIDDLE)
  text(slide, LEFT, 2.95, 4.0, 0.7,
       "of shots go in when a projectile model plans the throw alone", 17, INK)
  text(slide, LEFT, 4.05, 4.0, 0.8,
       "It ignores air drag, wind, the ball's weight, and motors that lag"
       " the plan. The rim leaves 7 cm of clearance.", 12, MUTED)
  picture(slide, "results/dr20_hard/grid_frame_150.png", 4.85, 1.2, 4.7, 3.7)


def baseline_alone(slide) -> None:
  clear(slide)
  title(slide, "The baseline works, until the world differs from its model")
  text(slide, LEFT, 1.0, 5.1, 0.3, "Baseline alone, anywhere on the half court",
       13, MUTED)
  picture(slide, FIGURES + "baseline_alone.png", LEFT, 1.3, 5.2, 3.4)
  text(slide, 5.85, 1.0, 3.7, 0.3, "The same, by distance", 13, MUTED)
  picture(slide, FIGURES + "baseline_by_distance.png", 5.85, 1.3, 3.7, 3.4)
  text(slide, LEFT, 4.75, RIGHT - LEFT, 0.35,
       "It plans once and never looks again, so any error at release is a miss.",
       14, NAVY, bold=True, align=PP_ALIGN.CENTER)
  slide.notes_slide.notes_text_frame.text = (
      "The scripted baseline by itself, 2,048 shots per condition, robot"
      " anywhere on the half court, rim height 0.9-1.5 m"
      " (results/baseline_ablation). Ideal (no air, nominal motor gains):"
      " 75.4%, median miss 5 cm; 100% inside 2 m, 86% at 2-3 m, 61-74% beyond"
      " 3 m. Motor gains randomized by +-10%: 13.4%; by +-20%: 7.1%, median"
      " miss 71 cm. Air drag only: 14.1%; 89% inside 2 m and 0% beyond,"
      " because every longer shot lands short. Drag plus wind up to 3 m/s:"
      " 14.4%. Drag, wind and ball weight +-30%: 13.6%. Everything together:"
      " 5.9% (5.5% on the evaluation seed used elsewhere in the deck). In the"
      " first experiment, straight-on shots from 1.5-2.5 m, the baseline made"
      " 96% with exact motors and 18% with gains off by up to 20%."
  )


def method(slide) -> None:
  clear(slide)
  title(slide, "Keep the physics. Learn the correction.")
  picture(slide, FIGURES + "method.png", LEFT, 1.05, RIGHT - LEFT, 2.85)
  w, gap, y = 2.9, 0.2, 4.05
  for index, (value, label) in enumerate((
      ("50 Hz", "closed-loop correction"),
      ("±0.5 rad", "added to four joints"),
      ("+10", "reward for a make"),
  )):
    chip(slide, LEFT + index * (w + gap), y, w, 1.05, value, label,
         ORANGE, value_size=24)


def variations(slide) -> None:
  clear(slide)
  title(slide, "Every shot is different")
  picture(slide, FIGURES + "court_positions.png", LEFT, 1.1, 4.0, 3.6)
  text(slide, LEFT, 4.75, 4.0, 0.3, "The robot stands anywhere on the half court",
       12, MUTED, align=PP_ALIGN.CENTER)
  chips = (
      ("1 to 7 m", "from the rim"),
      ("up to 90°", "off straight on"),
      ("0.9 to 1.5 m", "rim height"),
      ("up to 3 m/s", "wind, any direction"),
      ("±30%", "ball weight"),
      ("±20%", "motor gains (hidden)"),
  )
  w, h, gap_x, gap_y, x0, y0 = 2.35, 1.2, 0.15, 0.13, 4.7, 1.1
  for index, (value, label) in enumerate(chips):
    chip(slide, x0 + (index % 2) * (w + gap_x), y0 + (index // 2) * (h + gap_y),
         w, h, value, label, NAVY, value_size=22)


def training(slide) -> None:
  clear(slide)
  title(slide, "4,096 robots practise at once")
  picture(slide, "results/dr20_hard/grid_frame_150.png", LEFT, 1.15, 6.3, 3.9)
  stat_column(slide, (
      ("4,096", "simulated robots in parallel", NAVY),
      ("70 min", "of training on one GPU", NAVY),
  ))


def result(slide) -> None:
  clear(slide)
  title(slide, "The correction takes it from 5.5% to 93.7%")
  stat_column(slide, (
      ("5.5%", "physics baseline", BLUE),
      ("93.7%", "with learned correction", ORANGE),
  ), x=LEFT, w=2.7)
  picture(slide, FIGURES + "training_curve.png", 3.4, 1.1, 6.15, 3.7)
  text(slide, 3.4, 4.85, 6.15, 0.3,
       "2,048 unseen shots; one training run", 11, MUTED, align=PP_ALIGN.RIGHT)


def court_map(slide) -> None:
  clear(slide)
  title(slide, "It works from almost anywhere on the court")
  for x, name, label, color in (
      (1.0, "baseline", "Physics baseline: 6%", BLUE),
      (5.45, "policy", "With learned correction: 94%", ORANGE),
  ):
    text(slide, x, 1.0, 3.55, 0.35, label, 15, color, bold=True,
         align=PP_ALIGN.CENTER)
    picture(slide, FIGURES + f"court_map_{name}.png", x, 1.38, 3.55, 3.15)
  picture(slide, FIGURES + "court_map_scale.png", 3.5, 4.6, 3.0, 0.55)


def by_distance(slide) -> None:
  clear(slide)
  title(slide, "Reliable out to 5 m")
  picture(slide, FIGURES + "by_distance.png", LEFT, 1.1, 6.3, 3.95)
  stat_column(slide, (
      ("99%", "from the free-throw line", ORANGE),
      ("98%", "from the three-point line", ORANGE),
      ("58%", "from 7 m, near halfway", ORANGE),
  ))


def by_angle(slide) -> None:
  clear(slide)
  title(slide, "The angle barely matters, until the corner")
  picture(slide, FIGURES + "by_angle.png", LEFT, 1.1, 6.3, 3.95)
  stat_column(slide, (
      ("96%", "straight on", ORANGE),
      ("92 to 94%", "at 60°", ORANGE),
      ("78 to 85%", "from the corners", ORANGE),
  ))


def side_by_side(slide) -> None:
  clear(slide)
  title(slide, "Same shot, both controllers")
  picture(slide, "results/dr20_hard/shots_frame.png", LEFT, 1.1, RIGHT - LEFT,
          2.6)
  w = 4.45
  chip(slide, LEFT, 3.9, w, 1.15, "0 of 6", "physics baseline", BLUE, 28)
  chip(slide, RIGHT - w, 3.9, w, 1.15, "5 of 6", "with learned correction",
       ORANGE, 28)


def demo(slide) -> None:
  clear(slide)
  title(slide, "Live demo")
  card(slide, LEFT, 1.6, RIGHT - LEFT, 1.0, NAVY)
  text(slide, LEFT + 0.3, 1.6, RIGHT - LEFT - 0.6, 1.0,
       ".venv/bin/mjpython scripts/demo.py", 22, WHITE, font="Courier New",
       anchor=MSO_ANCHOR.MIDDLE)
  text(slide, LEFT, 3.05, RIGHT - LEFT, 0.9,
       "Each shot plays twice under identical conditions: the physics"
       " baseline, then with the learned correction.", 17, INK)


def limits(slide) -> None:
  clear(slide)
  title(slide, "Limits and next steps")
  columns = (
      (LEFT, "Limits", (
          "Simulation only",
          "Joint speeds of 5 to 6 rad/s; a real UR5e allows about 3.1",
          "The policy is told the wind and the ball's drag",
          "One training run per result",
      )),
      (5.1, "Next steps", (
          "More seeds and evaluations",
          "Randomize link inertias in training",
          "Respect the real joint speed limits",
          "Hide the wind from the policy",
          "Longer shots and corners",
          "Try the real arm",
      )),
  )
  for x, heading, items in columns:
    card(slide, x, 1.15, 4.45, 3.9)
    text(slide, x + 0.3, 1.35, 3.85, 0.4, heading, 16, ORANGE, bold=True)
    text(slide, x + 0.3, 1.9, 3.85, 3.0, list(items), 14, INK, spacing=9)


def replace_text(slide, old: str, new: str) -> int:
  """Replaces text inside runs, keeping their formatting."""
  count = 0
  frames = []
  for shape in slide.shapes:
    if shape.has_text_frame:
      frames.append(shape.text_frame)
    if shape.has_table:
      frames += [cell.text_frame for row in shape.table.rows for cell in row.cells]
  for frame in frames:
    for paragraph in frame.paragraphs:
      for run in paragraph.runs:
        if old in run.text:
          run.text = run.text.replace(old, new)
          count += 1
  return count


def fix_footer_number(slide, number: int) -> None:
  """Sets a typed page number in the footer band to the slide's real number."""
  for shape in slide.shapes:
    if (
        shape.has_text_frame
        and not shape.is_placeholder
        and shape.top > Inches(5.2)
        and re.fullmatch(r"\d+", shape.text_frame.text.strip())
    ):
      shape.text_frame.paragraphs[0].runs[0].text = str(number)


def main() -> None:
  source, output = sys.argv[1], sys.argv[2]
  deck = Presentation(source)
  # A new slide 3, on the baseline alone; everything after it moves down one.
  layout = next(l for l in deck.slide_layouts if l.name == "CONTENT")
  added = deck.slides.add_slide(layout)
  for shape in list(added.placeholders):
    if shape.placeholder_format.type != PP_PLACEHOLDER.SLIDE_NUMBER:
      shape._element.getparent().remove(shape._element)  # pylint: disable=protected-access
  order = deck.slides._sldIdLst  # pylint: disable=protected-access
  entry = order[-1]
  order.remove(entry)
  order.insert(2, entry)
  slides = list(deck.slides)
  builders = {
      2: problem, 3: baseline_alone, 4: method, 5: variations, 6: training,
      7: result, 8: court_map, 9: by_distance, 10: by_angle, 11: side_by_side,
      12: demo, 19: limits,
  }
  for number, build in builders.items():
    build(slides[number - 1])

  # The Gazebo section: typos, page numbers, and which policy it tests.
  for number in range(13, 19):
    fix_footer_number(slides[number - 1], number)
  text(slides[12], 4.5, 0.47, 5.05, 0.3,
       "Tested with the earlier policy: straight-on shots, 1.5 to 3.6 m, no wind",
       11, MUTED, align=PP_ALIGN.RIGHT)
  fixes = (
      (14, "2.4 cm off on,", "2.4 cm off,"),
      (17, "interias", "inertias"),
  )
  for number, old, new in fixes:
    print(f"slide {number}: {replace_text(slides[number - 1], old, new)} x {old!r}")
  # Slides 16 and 18 carry copies of the notes of slides 13 and 17.
  for number in (16, 18):
    slides[number - 1].notes_slide.notes_text_frame.text = ""
  slides[18].notes_slide.notes_text_frame.text = (
      "Joint speeds: about 4.7 rad/s at free-throw distance and about 6 rad/s"
      " at three-point distance in the earlier runs, against a real UR5e"
      " limit of about 3.1 rad/s."
  )
  deck.save(output)
  print(f"wrote {output}")


if __name__ == "__main__":
  main()
