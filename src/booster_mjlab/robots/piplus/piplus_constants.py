"""HighTorque Pi Plus constants for booster_mjlab.

The robot model (``xmls/piplus.xml`` + meshes) is a byte-identical copy of the
Pi Plus model used by the AMP_mjlab walk task and the GMR retarget pipeline.
The arm actuators are position servos (kp 6, kd 0.6, effort 10, armature 0.01317,
frictionloss 0.2, 0-5 physics-step latency). The leg actuators use the model from
the system identification of the real robot (see "Leg actuator model" below).

The changes to the spec: the leg joint force cap (LEG_FORCE_CAP), and additions
that do not affect the dynamics:
the XML's own ``<position>`` actuators are deleted (mjlab re-adds them from the
configs below) and two ``*_foot_sole`` sites are added for the foot-clearance
sensor.
"""

from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityCfg
from mjlab.entity.entity import EntityArticulationInfoCfg
from mjlab.utils.spec_config import CollisionCfg

from booster_mjlab import BOOSTER_MJLAB_SRC_PATH
from booster_mjlab.robots.piplus.leg_motor import LegMotorActuatorCfg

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


# TEMPORARY experiment: remove the MJCF's passive joint damping (0.25 arms / 0.75
# legs Nm*s/rad, on top of the actuator kd). Booster's K1 has none. Set to False to
# get the real robot's model back.
REMOVE_PASSIVE_DAMPING = True


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(PIPLUS_XML))
    if REMOVE_PASSIVE_DAMPING:
        for joint in spec.joints:
            if joint.type != mujoco.mjtJoint.mjJNT_FREE:
                joint.damping = np.zeros(3)
    # Leg joint force cap above the torque limit of the model (see LEG_FORCE_CAP).
    for joint in spec.joints:
        if re.fullmatch("|".join(LEG_JOINT_NAMES), joint.name):
            joint.actfrcrange = [-LEG_FORCE_CAP, LEG_FORCE_CAP]
            joint.actfrclimited = mujoco.mjtLimited.mjLIMITED_TRUE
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

##
# Leg actuator model (system identification of the real robot, handoff
# SIM_RL_HANDOFF.md). All 12 leg joints share one model:
#
# * PD gains kp 50, kd 2.0 (hip roll too).
# * Armature 0.02, Coulomb friction loss 0.3 Nm, no passive viscous damping
#   (REMOVE_PASSIVE_DAMPING above).
# * Torque-speed limit on the driving side only (stall torque 32 Nm, no-load
#   speed 8 rad/s, limit 20 Nm). The limit is 20 Nm up to 3 rad/s and 0 Nm from
#   8 rad/s on (no braking by the motor itself). A braking torque (torque against
#   the joint velocity) is limited to 20 Nm at every speed (leg_motor.py).
# * The PD law runs explicitly in every physics step (LegMotorActuator) because
#   the torque limit depends on the joint velocity of that step.
# * Command delay of 2 to 4 physics steps (10 to 20 ms): the whole round trip of
#   the real actuator, one value per environment for all leg joints
#   (``randomize_leg_actuators``, mdp/actuator_model.py).
#
# These are the nominal values. ``randomize_leg_actuators`` and the
# armature/friction events of the Pi Plus env cfg randomize them per environment.
##

LEG_KP = 50.0
LEG_KD = 2.0
LEG_ARMATURE = 0.02
LEG_FRICTIONLOSS = 0.3
LEG_STALL_TORQUE = 32.0  # Nm; with LEG_EFFORT_LIMIT it gives the knee at 3 rad/s
LEG_EFFORT_LIMIT = 20.0  # Nm; TAU_PEAK and TAU_BRAKE of the handoff
LEG_NO_LOAD_SPEED = 8.0  # rad/s; W0 of the handoff
# MuJoCo cap of the leg motors and of the leg joints (actuatorfrcrange). It is
# above LEG_EFFORT_LIMIT so that the torque randomization (up to x1.1 x1.03)
# is not cut by it. The torque limit of the model is LEG_EFFORT_LIMIT.
LEG_FORCE_CAP = 25.0
# Round trip of the real actuator (command to torque in the joint state): 10 to
# 20 ms. The model has this as the command delay only, with no extra delay of
# the joint state in the observation.
LEG_DELAY_LAG_MIN = 2  # physics steps (10 ms)
LEG_DELAY_LAG_MAX = 4  # physics steps (20 ms)
LEG_JOINT_NAMES = (
    ".*_hip_pitch_joint",
    ".*_hip_roll_joint",
    ".*_thigh_joint",
    ".*_calf_joint",
    ".*_ankle_pitch_joint",
    ".*_ankle_roll_joint",
)

PIPLUS_ACTUATOR_LEG = LegMotorActuatorCfg(
    target_names_expr=LEG_JOINT_NAMES,
    stiffness=LEG_KP,
    damping=LEG_KD,
    effort_limit=LEG_FORCE_CAP,
    saturation_effort=LEG_STALL_TORQUE,
    velocity_limit=LEG_NO_LOAD_SPEED,
    armature=LEG_ARMATURE,
    frictionloss=LEG_FRICTIONLOSS,
    delay_min_lag=LEG_DELAY_LAG_MIN,
    delay_max_lag=LEG_DELAY_LAG_MAX,
    # The lag is set once per environment by randomize_leg_actuators and again after every reset by apply_leg_lags. Hold it.
    delay_hold_prob=1.0,
)

##
# Keyframe: the AMP_mjlab default pose (it is the action offset, so it must
# stay the same as the pose the deployed policy interface uses).
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0, 0, 0.3573),
    joint_pos={
        "r_shoulder_pitch_joint": -1.6361,
        "r_shoulder_roll_joint": -1.0965,
        "r_upper_arm_joint": -0.4169,
        "r_elbow_joint": -1.0214,
        "l_shoulder_pitch_joint": 1.6361,
        "l_shoulder_roll_joint": 1.0965,
        "l_upper_arm_joint": 0.4169,
        "l_elbow_joint": 1.0214,
        "r_hip_pitch_joint": 0.4815,
        "r_hip_roll_joint": -0.1121,
        "r_thigh_joint": -0.1040,
        "r_calf_joint": 0.7871,
        "r_ankle_pitch_joint": 0.2166,
        "r_ankle_roll_joint": 0.1468,
        "l_hip_pitch_joint": -0.4815,
        "l_hip_roll_joint": 0.1121,
        "l_thigh_joint": 0.1040,
        "l_calf_joint": -0.7871,
        "l_ankle_pitch_joint": -0.2166,
        "l_ankle_roll_joint": -0.1468,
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
    actuators=(PIPLUS_ACTUATOR_ARM, PIPLUS_ACTUATOR_LEG),
    soft_joint_pos_limit_factor=0.9,
)


# Action scale per joint (rad per unit action).
#
# PIPLUS_ACTION_SCALE is Booster's ORIGINAL K1 scale, copied by joint type:
#   hip pitch 0.2125, hip roll 0.2375, hip yaw (thigh) 0.1197, knee (calf) 0.35,
#   ankle pitch/roll 0.1915, arms (shoulder/elbow) 0.35.
# The deployed controller must use the same per-joint scale. Note: with the Pi Plus
# effort limit 20 Nm and kp 50, the torque saturates at 0.4 rad of position error,
# i.e. at an action of ~1.1 for the knee/arms.
PIPLUS_ACTION_SCALE: float | dict[str, float] = {
    r".*_hip_pitch_joint": 0.2125,
    r".*_hip_roll_joint": 0.2375,
    r".*_thigh_joint": 0.1197,
    r".*_calf_joint": 0.35,
    r".*_ankle_pitch_joint": 0.1915,
    r".*_ankle_roll_joint": 0.1915,
    r".*_shoulder_pitch_joint": 0.35,
    r".*_shoulder_roll_joint": 0.35,
    r".*_upper_arm_joint": 0.35,
    r".*_elbow_joint": 0.35,
}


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
