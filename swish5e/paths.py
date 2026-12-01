"""Filesystem locations used across the package."""

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXTERNAL = REPO_ROOT / "external"
UR5E_XML = EXTERNAL / "mujoco_menagerie" / "universal_robots_ur5e" / "ur5e.xml"
