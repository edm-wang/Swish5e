"""Overlays the ball's flight from one shot of a rendered clip onto one image.

  python scripts/strobe_figure.py --video=results/dr20_v2/compare.mp4 \
      --start=0 --end=98 --output=results/dr20_v2/shot_strobe.png

The background is the frame at `--pose` (the arm near release). The ball is
copied in from every `--every`-th frame between `--start` and `--end`, which
are the first and one-past-last frame of the shot.
"""

from absl import app
from absl import flags
import imageio.v3 as iio
import numpy as np
from PIL import Image

_VIDEO = flags.DEFINE_string("video", None, "Clip from render_shot.py.", required=True)
_OUTPUT = flags.DEFINE_string("output", None, "Output png.", required=True)
_START = flags.DEFINE_integer("start", 0, "First frame of the shot.")
_END = flags.DEFINE_integer("end", 98, "One past the last frame of the shot.")
_POSE = flags.DEFINE_integer("pose", 36, "Frame used as the background.")
_EVERY = flags.DEFINE_integer("every", 2, "Frames between ball copies.")
_SCALE = flags.DEFINE_integer("scale", 2, "Output upscaling factor.")


def _ball_mask(frame: np.ndarray) -> np.ndarray:
  """Pixels with the ball's orange, which nothing else in the scene has."""
  r, g, b = (frame[..., i].astype(int) for i in range(3))
  return (r > 170) & (g > 70) & (g < 190) & (b < 90) & (r - b > 110)


def main(argv):
  del argv
  frames = iio.imread(_VIDEO.value)
  image = frames[_POSE.value].copy()
  for index in range(_START.value, _END.value, _EVERY.value):
    mask = _ball_mask(frames[index])
    image[mask] = frames[index][mask]
  out = Image.fromarray(image)
  scale = _SCALE.value
  out = out.resize((out.width * scale, out.height * scale), Image.LANCZOS)
  out.save(_OUTPUT.value)
  print(f"wrote {_OUTPUT.value}")


if __name__ == "__main__":
  app.run(main)
