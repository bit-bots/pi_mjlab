"""HighTorque Pi Plus constants for booster_mjlab.

The robot model (``xmls/piplus.xml`` + meshes) is a byte-identical copy of the
Pi Plus model used by the AMP_mjlab walk task and the GMR retarget pipeline.
The actuators (PD gains, effort limit, armature, friction loss, 0-5 physics-step
latency) are the same numbers as AMP_mjlab's ``piplus_constants.py``, so a
policy trained here matches the real robot's actuation:

* arms:      kp 6,  kd 0.6, effort 10, armature 0.01317, frictionloss 0.2
* hip roll:  kp 50, kd 1.4, effort 20, armature 0.01316, frictionloss 0.2
* other leg: kp 50, kd 1.1, effort 20, armature 0.01316, frictionloss 0.2

The only changes to the spec are additions that do not affect the dynamics:
the XML's own ``<position>`` actuators are deleted (mjlab re-adds them from the
configs below) and two ``*_foot_sole`` sites are added for the foot-clearance
sensor.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.entity.entity import EntityArticulationInfoCfg
from mjlab.utils.spec_config import CollisionCfg

from booster_mjlab import BOOSTER_MJLAB_SRC_PATH

##
# MJCF and assets.
##

PIPLUS_XML: Path = BOOSTER_MJLAB_SRC_PATH / "robots" / "piplus" / "xmls" / "piplus.xml"
assert PIPLUS_XML.exists()

# Foot sole sites for the foot-clearance sensor: on the sole plane (z = -0.05 in
# the ankle-roll link frame, the bottom of the foot capsules), at the middle of
# the foot's footprint (x from about -0.11 to +0.055).
SOLE_SITE_POS = (-0.027, 0.0, -0.05)

SITE_NAMES = ("l_foot", "r_foot")
SOLE_SITE_NAMES = ("l_foot_sole", "r_foot_sole")
FOOT_GEOMS = tuple(
    f"{side}_ankle_roll_link_collision{i}" for side in ("l", "r") for i in range(5)
)
FOOT_BODIES = ("l_ankle_roll_link", "r_ankle_roll_link")
ROOT_BODY = "base_link"
TORSO_BODY = "torso_link"


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(PIPLUS_XML))
    # Drop the XML's built-in <position> actuators: mjlab re-adds them from the
    # actuator configs below, so keeping them would double the actuation.
    for act in list(spec.actuators):
        spec.delete(act)
    for side, body_name in (("l", "l_ankle_roll_link"), ("r", "r_ankle_roll_link")):
        body = spec.body(body_name)
        body.add_site(name=f"{side}_foot_sole", pos=list(SOLE_SITE_POS), size=[0.005, 0, 0])
    return spec


##
# Actuators (same numbers as AMP_mjlab). Delay is in PHYSICS steps: at a 5 ms
# physics step (decimation 4 -> 50 Hz control), 5 steps = 25 ms.
##

ACTUATOR_LAG_MIN = 0
ACTUATOR_LAG_MAX = 5

PIPLUS_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
    target_names_expr=(
        ".*_shoulder_pitch_joint",
        ".*_shoulder_roll_joint",
        ".*_upper_arm_joint",
        ".*_elbow_joint",
    ),
    stiffness=6.0,
    damping=0.6,
    effort_limit=10.0,
    armature=0.01317,
    frictionloss=0.2,
    delay_min_lag=ACTUATOR_LAG_MIN,
    delay_max_lag=ACTUATOR_LAG_MAX,
)

# Hip roll has a stiffer derivative gain (kd 1.4) for lateral stability.
PIPLUS_ACTUATOR_HIP_ROLL = BuiltinPositionActuatorCfg(
    target_names_expr=(".*_hip_roll_joint",),
    stiffness=50.0,
    damping=1.4,
    effort_limit=20.0,
    armature=0.01316,
    frictionloss=0.2,
    delay_min_lag=ACTUATOR_LAG_MIN,
    delay_max_lag=ACTUATOR_LAG_MAX,
)

PIPLUS_ACTUATOR_LEG = BuiltinPositionActuatorCfg(
    target_names_expr=(
        ".*_hip_pitch_joint",
        ".*_thigh_joint",
        ".*_calf_joint",
        ".*_ankle_pitch_joint",
        ".*_ankle_roll_joint",
    ),
    stiffness=50.0,
    damping=1.1,
    effort_limit=20.0,
    armature=0.01316,
    frictionloss=0.2,
    delay_min_lag=ACTUATOR_LAG_MIN,
    delay_max_lag=ACTUATOR_LAG_MAX,
)

##
# Keyframe: the AMP_mjlab default pose (it is the action offset, so it must
# stay the same as the pose the deployed policy interface uses).
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0, 0, 0.3425),
    joint_pos={
        "r_shoulder_pitch_joint": -1.6300,
        "r_shoulder_roll_joint": -1.0965,
        "r_upper_arm_joint": -0.4189,
        "r_elbow_joint": -1.0192,
        "l_shoulder_pitch_joint": 1.6300,
        "l_shoulder_roll_joint": 1.0965,
        "l_upper_arm_joint": 0.4189,
        "l_elbow_joint": 1.0192,
        "r_hip_pitch_joint": 0.4758,
        "r_hip_roll_joint": -0.1643,
        "r_thigh_joint": 0.0880,
        "r_calf_joint": 0.7859,
        "r_ankle_pitch_joint": 0.1900,
        "r_ankle_roll_joint": 0.1626,
        "l_hip_pitch_joint": -0.4758,
        "l_hip_roll_joint": 0.1643,
        "l_thigh_joint": -0.0880,
        "l_calf_joint": -0.7859,
        "l_ankle_pitch_joint": -0.1900,
        "l_ankle_roll_joint": -0.1626,
    },
    joint_vel={".*": 0.0},
)

# Collision: all named *_collision[0-9] geoms, same as AMP_mjlab.
FULL_COLLISION = CollisionCfg(
    geom_names_expr=(r".*_collision[0-9]$",),
    contype=1,
    conaffinity=1,
    condim=3,
    priority=1,
    friction=(0.6,),
)

PIPLUS_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(PIPLUS_ACTUATOR_ARM, PIPLUS_ACTUATOR_HIP_ROLL, PIPLUS_ACTUATOR_LEG),
    soft_joint_pos_limit_factor=0.9,
)


def _build_action_scale(
    articulation: EntityArticulationInfoCfg, factor: float
) -> dict[str, float]:
    """joint-name regex -> factor * effort_limit / stiffness (Booster's rule)."""
    out: dict[str, float] = {}
    for a in articulation.actuators:
        assert a.effort_limit is not None and a.stiffness is not None
        for n in a.target_names_expr:
            out[n] = factor * a.effort_limit / a.stiffness
    return out


# Booster's rule (0.25 * effort / kp per joint group): legs 0.1, arms 0.417. This
# is the action scale of the Pi Plus tasks. NOTE: the deployed controller must use
# the same per-joint scale (AMP_mjlab and the older deployment used a flat 0.1).
PIPLUS_ACTION_SCALE: float | dict[str, float] = _build_action_scale(
    PIPLUS_ARTICULATION, 0.25
)
# Flat scale of the older AMP_mjlab setup, for reference.
PIPLUS_ACTION_SCALE_FLAT: float = 0.1


def get_piplus_robot_cfg(
    default_keyframe: EntityCfg.InitialStateCfg = HOME_KEYFRAME,
) -> EntityCfg:
    """Fresh Pi Plus EntityCfg (avoids shared-mutation issues)."""
    return EntityCfg(
        init_state=default_keyframe,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=PIPLUS_ARTICULATION,
    )
