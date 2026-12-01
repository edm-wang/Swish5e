"""Names and fixed poses for the UR5e throwing arm."""

# Prefix the arm gets when it is attached to the scene.
PREFIX = "ur5e/"

JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
ACTUATORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
)
# The policy moves the first four joints: pan aims, the other three throw.
NUM_ACTIVE = 4

# Site at the centre of the held ball, on the tool flange.
CRADLE_SITE = "cradle"
# Distance from the flange face to the ball centre.
CRADLE_OFFSET = 0.05

# Height of the robot base above the floor (it stands on a pedestal).
BASE_POS = (0.0, 0.0, 0.5)

# Pose of (shoulder_lift, elbow, wrist_1) at the moment of release, and the
# fixed angles of (wrist_2, wrist_3). At this pose the ball is behind and above
# the shoulder, moving up and forward: a catapult released before the top.
RELEASE_POSE = (-2.6, 0.5, -1.2)
WRIST_HOLD = (1.5708, 0.0)
