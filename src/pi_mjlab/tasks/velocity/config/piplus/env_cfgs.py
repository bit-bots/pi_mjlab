"""HighTorque Pi Plus velocity tracking environment configurations.

Everything not listed here (rewards, curricula, domain randomization, terrain,
terminations, commands) comes unchanged from the Booster velocity task in
``pi_mjlab.tasks.velocity.velocity_env_cfg``. This file only maps the
robot-specific names (bodies, joints, sensors, sites) and rescales a few
length-dependent numbers to the smaller Pi Plus; see the comments.
"""

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.utils.spec_config import CollisionCfg
from mjlab.envs.mdp.terminations import root_height_below_minimum
from mjlab.tasks.velocity import mdp

from pi_mjlab.robots.booster_k1.sensors import (
    FootClearanceSensorCfg,
    FootSoleGridPatternCfg,
)
from pi_mjlab.robots.piplus.piplus_constants import (
    FOOT_BODIES,
    FOOT_GEOMS,
    PIPLUS_ACTION_SCALE,
    ROOT_BODY,
    SITE_NAMES,
    SOLE_SITE_NAMES,
    TORSO_BODY,
    get_piplus_robot_cfg,
)
from pi_mjlab.mdp.actuator_model import apply_leg_lags, randomize_leg_actuators
from pi_mjlab.mdp.events import randomize_gyro_bias, randomize_imu_mounting_bias
from pi_mjlab.mdp.observations import imu_gyro_biased, imu_projected_gravity_biased
from pi_mjlab.tasks.velocity.mdp.rewards import (
    feet_yaw_parallel_penalty,
    standing_pose_deviation_l1,
)
from pi_mjlab.tasks.velocity.mdp.gait_phase import (
    GaitPhaseActionCfg,
    gait_foot_height_penalty,
    gait_frequency_penalty,
    gait_frequency_range,
    gait_phase_obs,
    stand_flag_obs,
)
from pi_mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

# Booster's foot-clearance target is 0.06 m for the K1 (base height 0.51 m).
# Pi Plus stands at 0.358 m, so scale by the height ratio (0.7).
FOOT_TARGET_HEIGHT = 0.04

# Gait phase: the policy sets the clock frequency inside this range (Hz). The
# reference sole height is a half-sine bump with this peak (m).
GAIT_FREQ_RANGE_HZ = (1.0, 2.0)
# A policy action of 0 gives this frequency.
GAIT_FREQ_START_HZ = 1.5
# The upper limit goes to this value when the speed range first grows (stage 1
# of the "command_vel" curriculum).
GAIT_FREQ_FAST_MAX_HZ = 3.0
GAIT_REFERENCE_PEAK_HEIGHT = 0.03
GAIT_FOOT_HEIGHT_WEIGHT = -1.0
# The penalty is 2x for a total command (|v_xy| + |w_z|) below 0.3.
GAIT_LOW_SPEED_THRESHOLD = 0.3
GAIT_LOW_SPEED_SCALE = 2.0
GAIT_FREQUENCY_WEIGHT = -0.05
STAND_POSE_WEIGHT = -1.0
# Weight of the linear velocity tracking reward (Booster: 2.25).
TRACK_LINEAR_VELOCITY_WEIGHT = 2.25
# The two weights go to these values when the speed range first grows. With the
# two high weights from the start, the robot did not learn to stay up (runs
# walk_legmodel_v5 and v6). Each high weight alone did not cause this
# (500-iteration tests).
STAND_POSE_FAST_WEIGHT = -3.0
TRACK_LINEAR_VELOCITY_FAST_WEIGHT = 3.5
# Maximum forward command (m/s) of each stage of the "command_vel" curriculum
# (Booster: 1.2, 1.5, 1.5, 1.75). The other command ranges do not change.
FORWARD_SPEED_STAGES = (1.2, 1.6, 1.8, 2.0)
# Linear velocity tracking at very small commands (norm 0 to 0.2 m/s): half the
# tolerance and twice the reward. Both fade out over the next 0.1 m/s.
LOW_COMMAND_STD_SCALE = 0.5
LOW_COMMAND_WEIGHT_SCALE = 2.0

# Sensor names of the Pi Plus XML (the K1 XML calls them imu_lin_vel/imu_ang_vel).
_SENSOR_REMAP = {
    "robot/imu_ang_vel": "robot/gyro",
    "robot/imu_lin_vel": "robot/local_linvel",
}

# Joint-name regexes for the upper-body posture reward (the Pi Plus has no head
# joints). Booster's K1 groups: head, shoulder (pitch/roll), elbow (pitch/yaw).
# Pi Plus: shoulder_pitch/roll, upper_arm (yaw-like), elbow (pitch).
_UPPER_BODY_JOINTS = (
    r".*_shoulder_pitch_joint",
    r".*_shoulder_roll_joint",
    r".*_upper_arm_joint",
    r".*_elbow_joint",
)
# The penalty is mean((error / std)^2) per joint, so a larger std is a looser
# penalty. Booster's K1 values (standing 0.05, walking 0.15, running 0.5/0.2/0.35)
# pinned the arms to the default pose. The arms are now also in the AMP
# discriminator features, and the reference arms move with a standard deviation of
# 0.17-0.61 rad. Standing tolerance is doubled; walking/running are off (below).
_STD_STANDING = {
    r".*_shoulder_pitch_joint": 0.1,
    r".*_shoulder_roll_joint": 0.1,
    r".*_upper_arm_joint": 0.1,
    r".*_elbow_joint": 0.1,
}
# Walking and running: the arm penalty is switched off (std 100 rad makes
# (error / std)^2 ~ 0), so the arms are only shaped by the AMP discriminator then.
_STD_WALKING = {
    r".*_shoulder_pitch_joint": 100.0,
    r".*_shoulder_roll_joint": 100.0,
    r".*_upper_arm_joint": 100.0,
    r".*_elbow_joint": 100.0,
}
_STD_RUNNING = dict(_STD_WALKING)


def piplus_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Pi Plus rough terrain velocity tracking configuration (not supported)."""
    raise NotImplementedError(
        "TODO: Pi Plus rough terrain is not ported. The flat task draws the "
        "floor friction on the plane geom and gives the floor priority 1 over "
        "the robot (priority 0) so that the floor friction and turf compliance "
        "decide the robot-floor contact (see piplus_flat_env_cfg). The rough "
        "generator terrain needs the same treatment for its heightfield geoms "
        "(geom names, friction event, contact budgets) before it can be used."
    )


# Minimum base height (m) before the episode ends; standing height is 0.357.
MIN_BASE_HEIGHT = 0.25

# Weight of the feet-parallel (yaw) penalty. It is a mean squared angle in rad^2.
FEET_YAW_PARALLEL_WEIGHT = -1.0


def _piplus_base_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Pi Plus velocity tracking configuration (terrain set by the caller)."""
    cfg = make_velocity_env_cfg()

    cfg.scene.entities = {"robot": get_piplus_robot_cfg()}

    # Fall termination by base height. The tilt limit alone lets the policy
    # sit down upright (and the tilt termination is only stochastic). The
    # standing base is 0.357 m, so below MIN_BASE_HEIGHT the robot has
    # collapsed. The floor of the flat task is at z = 0.
    cfg.terminations["bad_base_height"] = TerminationTermCfg(
        func=root_height_below_minimum,
        params={"minimum_height": MIN_BASE_HEIGHT},
    )

    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="subtree",
            pattern=r"^(" + "|".join(FOOT_BODIES) + r")$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    nonfoot_ground_cfg = ContactSensorCfg(
        name="non_foot_ground_contact",
        primary=ContactMatch(
            mode="body",
            entity="robot",
            pattern=r".*",
            exclude=FOOT_BODIES,
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
    )
    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern=ROOT_BODY, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=ROOT_BODY, entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    foot_height_scan = FootClearanceSensorCfg(
        name="foot_height_scan",
        frame=tuple(
            ObjRef(type="site", name=s, entity="robot") for s in SOLE_SITE_NAMES
        ),
        # Sole grid over the Pi Plus foot footprint (x -0.11..0.055, y +-0.035).
        pattern=FootSoleGridPatternCfg(size=(0.15, 0.06), num_samples=(5, 3)),
        ray_alignment="yaw",
        max_distance=1.0,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=True,
        viz=FootClearanceSensorCfg.VizCfg(
            show_rays=True,
            hit_color=(1.0, 0.0, 1.0, 0.8),
            hit_sphere_color=(1.0, 0.0, 1.0, 1.0),
        ),
    )
    cfg.scene.sensors = (
        feet_ground_cfg,
        nonfoot_ground_cfg,
        self_collision_cfg,
        foot_height_scan,
    )

    if (
        cfg.scene.terrain is not None
        and cfg.scene.terrain.terrain_generator is not None
    ):
        cfg.scene.terrain.terrain_generator.curriculum = True

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = PIPLUS_ACTION_SCALE

    # One extra action dimension (last) sets the gait clock frequency.
    cfg.actions["gait_phase"] = GaitPhaseActionCfg(
        entity_name="robot",
        freq_min=GAIT_FREQ_RANGE_HZ[0],
        freq_start=GAIT_FREQ_START_HZ,
        freq_max=GAIT_FREQ_RANGE_HZ[1],
    )

    cfg.viewer.body_name = ROOT_BODY

    # Observation sensors: map the K1 sensor names onto the Pi Plus XML's sensors.
    for group in cfg.observations.values():
        for term in group.terms.values():
            params = getattr(term, "params", None)
            if params and params.get("sensor_name") in _SENSOR_REMAP:
                params["sensor_name"] = _SENSOR_REMAP[params["sensor_name"]]

    # The actor and the critic see the gait phase as (sin, cos), and a flag
    # that is 1 when all velocity commands are zero.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(
            func=gait_phase_obs
        )
        cfg.observations[group].terms["stand"] = ObservationTermCfg(
            func=stand_flag_obs, params={"command_name": "twist"}
        )

    assert cfg.commands is not None
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
    twist_cmd.rel_standing_envs = 0.2
    twist_cmd.viz.z_offset = 0.8

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FOOT_GEOMS
    # Trunk = pelvis (base_link) + torso; everything else is a limb.
    cfg.events["trunk_inertia"].params["asset_cfg"].body_names = (ROOT_BODY, TORSO_BODY)
    cfg.events["limb_inertia"].params["asset_cfg"].body_names = (
        rf"(?!({ROOT_BODY}|{TORSO_BODY})$).*",
    )

    cfg.rewards["track_linear_velocity"].weight = TRACK_LINEAR_VELOCITY_WEIGHT
    track_linear = cfg.rewards["track_linear_velocity"].params
    track_linear["low_command_std_scale"] = LOW_COMMAND_STD_SCALE
    track_linear["low_command_weight_scale"] = LOW_COMMAND_WEIGHT_SCALE
    cfg.rewards["upright"].params["asset_cfg"].body_names = (ROOT_BODY,)
    cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (ROOT_BODY,)

    # Looser torso rules (the gait looked stiff): wider upright tolerance and half
    # the weight (std^2 standing/walking/running: 0.2/0.25/0.35 -> 0.28/0.35/0.5, so
    # the reference's 7-20 degree lean costs less), and much weaker penalties on the
    # base roll/pitch rate (-0.01 -> -0.003) and whole-body angular momentum
    # (-0.005 -> -0.002).
    upright = cfg.rewards["upright"]
    upright.weight = 0.05  # 10x lower than the 0.5 above
    upright.params["std_standing"] = math.sqrt(0.28)
    upright.params["std_walking"] = math.sqrt(0.35)
    upright.params["std_running"] = math.sqrt(0.5)
    cfg.rewards["body_ang_vel"].weight = -0.003
    cfg.rewards["angular_momentum"].weight = -0.002

    for reward_name in ("foot_clearance", "foot_slip"):
        cfg.rewards[reward_name].params["asset_cfg"].site_names = SITE_NAMES
    cfg.rewards["foot_clearance"].params["target_height"] = FOOT_TARGET_HEIGHT
    cfg.rewards["foot_swing_height"].params["target_height"] = FOOT_TARGET_HEIGHT

    # Penalty for a foot lower than the reference height of the gait phase.
    cfg.rewards["gait_foot_height"] = RewardTermCfg(
        func=gait_foot_height_penalty,
        weight=GAIT_FOOT_HEIGHT_WEIGHT,
        params={
            "height_sensor_name": "foot_height_scan",
            "command_name": "twist",
            "peak_height": GAIT_REFERENCE_PEAK_HEIGHT,
            "command_threshold": 0.05,
            "low_speed_threshold": GAIT_LOW_SPEED_THRESHOLD,
            "low_speed_scale": GAIT_LOW_SPEED_SCALE,
        },
    )

    # A small penalty for a high gait clock frequency.
    cfg.rewards["gait_frequency"] = RewardTermCfg(
        func=gait_frequency_penalty, weight=GAIT_FREQUENCY_WEIGHT
    )

    # At stand (command close to zero), keep the joints near the default pose.
    cfg.rewards["stand_default_pose"] = RewardTermCfg(
        func=standing_pose_deviation_l1,
        weight=STAND_POSE_WEIGHT,
        params={"command_name": "twist", "command_threshold": 0.05},
    )

    # Feet parallel to the robot's heading (yaw). Active when walking straight and
    # when standing; it fades out when a yaw rate is commanded (the feet turn then).
    # The mean squared yaw of the walk policy was 0.10 rad^2 (rms 18 deg) before it.
    cfg.rewards["feet_yaw_parallel"] = RewardTermCfg(
        func=feet_yaw_parallel_penalty,
        weight=FEET_YAW_PARALLEL_WEIGHT,
        params={
            "command_name": "twist",
            "base_cfg": SceneEntityCfg("robot", body_names=(ROOT_BODY,)),
            "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_BODIES),
            "rotation_threshold": 0.3,
            "rotation_fade": 0.2,
        },
    )

    # Soft landing penalty: 2x the Booster stages (-0.0001/-0.001/-0.005).
    cfg.curriculum["soft_landing_weight"].params["stages"] = [
        {"step": 0, "weight": -0.0002},
        {"step": 1000 * 24, "weight": -0.002},
        {"step": 7000 * 24, "weight": -0.01},
    ]

    posture = cfg.rewards["upper_body_posture"].params
    posture["asset_cfg"].joint_names = _UPPER_BODY_JOINTS
    posture["std_standing"] = dict(_STD_STANDING)
    posture["std_walking"] = dict(_STD_WALKING)
    posture["std_running"] = dict(_STD_RUNNING)

    for metric_cfg in cfg.metrics.values():
        if "asset_cfg" in metric_cfg.params:
            metric_cfg.params["asset_cfg"].site_names = SITE_NAMES

    assert cfg.curriculum is not None
    assert "command_vel" in cfg.curriculum
    velocity_stages = cfg.curriculum["command_vel"].params["velocity_stages"]
    for stage, forward_max in zip(velocity_stages, FORWARD_SPEED_STAGES, strict=True):
        stage["lin_vel_x"] = (stage["lin_vel_x"][0], forward_max)
    for reward_name, start_weight, fast_weight in (
        ("track_linear_velocity", TRACK_LINEAR_VELOCITY_WEIGHT, TRACK_LINEAR_VELOCITY_FAST_WEIGHT),
        ("stand_default_pose", STAND_POSE_WEIGHT, STAND_POSE_FAST_WEIGHT),
    ):
        cfg.curriculum[f"{reward_name}_weight"] = CurriculumTermCfg(
            func=mdp.reward_curriculum,
            params={
                "reward_name": reward_name,
                "stages": [
                    {"step": 0, "weight": start_weight},
                    {"step": velocity_stages[1]["step"], "weight": fast_weight},
                ],
            },
        )

    if play:
        # The viewer does not restore the step count: use the final limit.
        gait_action = cfg.actions["gait_phase"]
        assert isinstance(gait_action, GaitPhaseActionCfg)
        gait_action.freq_max = GAIT_FREQ_FAST_MAX_HZ
    else:
        cfg.curriculum["gait_frequency_range"] = CurriculumTermCfg(
            func=gait_frequency_range,
            params={
                "stages": [
                    {"step": 0, "freq_max": GAIT_FREQ_RANGE_HZ[1]},
                    {"step": velocity_stages[1]["step"], "freq_max": GAIT_FREQ_FAST_MAX_HZ},
                ]
            },
        )

    # Actuator model of the real robot (system identification). The nominal
    # model is in piplus_constants.py. Once per environment (startup event; the
    # many parallel environments cover the spread, and a draw at every reset costs
    # time): PD gains, torque limit, speed limit and command delay of the legs
    # (randomize_leg_actuators; the delay is the whole round trip of the actuator,
    # with no extra delay of the observation), armature and Coulomb friction per
    # leg joint, and a gyro offset. The arms keep the generic pd_gains event.
    # The per-environment gyro offset (randomize_gyro_bias, +/-0.01 rad/s) covers part of the
    # gyro error, so the uniform noise is lower: +/-0.15 rad/s instead of +/-0.2.
    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.15, n_max=0.15)
    # Actuator index 0 is the arm group (PIPLUS_ARTICULATION = (ARM, LEG)).
    cfg.events["pd_gains"].params["asset_cfg"] = SceneEntityCfg("robot", actuator_ids=[0])

    def _legs() -> SceneEntityCfg:
        # One SceneEntityCfg per event: resolving rewrites the joint names.
        return SceneEntityCfg(
            "robot",
            joint_names=(".*_(hip_pitch|hip_roll|thigh|calf|ankle_pitch|ankle_roll)_joint",),
        )

    cfg.events["leg_actuators"] = EventTermCfg(
        func=randomize_leg_actuators, mode="startup", params={}
    )
    cfg.events["leg_lags"] = EventTermCfg(
        func=apply_leg_lags, mode="reset", params={}
    )
    cfg.events["leg_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="startup",
        params={"asset_cfg": _legs(), "operation": "abs", "ranges": (0.013, 0.035)},
    )
    cfg.events["leg_frictionloss"] = EventTermCfg(
        func=dr.joint_friction,
        mode="startup",
        params={"asset_cfg": _legs(), "operation": "abs", "ranges": (0.1, 0.6)},
    )
    cfg.events["gyro_bias"] = EventTermCfg(
        func=randomize_gyro_bias, mode="startup", params={"max_bias": 0.01}
    )
    # IMU mounting misalignment (roll and pitch, Gaussian std 0.01 rad), once
    # per environment. It rotates the actor gyro and projected gravity.
    cfg.events["imu_mounting_bias"] = EventTermCfg(
        func=randomize_imu_mounting_bias, mode="startup", params={"std_rad": 0.01}
    )
    # The critic shares some actor term objects: copy before the swap.
    for _name, _fn in (
        ("base_ang_vel", imu_gyro_biased),
        ("projected_gravity", imu_projected_gravity_biased),
    ):
        _term = dataclasses.replace(cfg.observations["actor"].terms[_name])
        _term.func = _fn
        cfg.observations["actor"].terms[_name] = _term

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.terminations.pop("illegal_contact", None)

        if cfg.scene.terrain is not None:
            if cfg.scene.terrain.terrain_generator is not None:
                cfg.scene.terrain.terrain_generator.curriculum = False
                cfg.scene.terrain.terrain_generator.num_cols = 5
                cfg.scene.terrain.terrain_generator.num_rows = 5
                cfg.scene.terrain.terrain_generator.border_width = 10.0

    return cfg


def piplus_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Pi Plus flat terrain velocity tracking configuration."""
    cfg = _piplus_base_env_cfg(play=play)

    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 60
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = 50

    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    # Contact priorities: robot 0 < floor 1. MuJoCo uses the friction, condim
    # and solver parameters of the geom with the higher priority alone, so the
    # randomized floor friction and the turf compliance ("terrain_contact")
    # decide every robot-floor contact. With the robot at priority 1 and the
    # floor at 0, the robot's own values won and the turf draw had no effect.
    cfg.scene.terrain.collisions = (
        CollisionCfg(
            geom_names_expr=(".*",),
            contype=1,
            conaffinity=1,
            condim=3,
            priority=1,
            friction=(1.0,),
        ),
    )
    robot = cfg.scene.entities["robot"]
    robot.collisions = tuple(
        dataclasses.replace(c, priority=0) for c in robot.collisions
    )
    # The foot friction draw (0.75 to 1.25, shared by both feet) moves to the
    # floor geom, because the floor decides the robot-floor friction.
    del cfg.events["foot_friction"]
    cfg.events["floor_friction"] = EventTermCfg(
        mode="startup",
        func=mdp.dr.geom_friction,
        params={
            "asset_cfg": SceneEntityCfg("terrain", geom_names=("terrain",)),
            "operation": "abs",
            "ranges": (0.75, 1.25),
            "shared_random": True,
        },
    )

    assert cfg.curriculum is not None
    cfg.curriculum.pop("terrain_levels", None)

    if play:
        # Training draws these once per env at startup. The viewer has one env,
        # so it draws all of them again at every reset: each reset gives a new
        # randomized robot, as one more training env. Training is unchanged.
        for name in (
            "floor_friction", "foot_friction", "encoder_bias", "pd_gains", "trunk_inertia", "limb_inertia",
            "leg_actuators", "leg_armature", "leg_frictionloss", "gyro_bias", "imu_mounting_bias",
        ):
            if name in cfg.events:
                cfg.events[name].mode = "reset"

        commands = cfg.commands
        assert commands is not None
        twist_cmd = commands["twist"]
        assert isinstance(twist_cmd, mdp.UniformVelocityCommandCfg)
        twist_cmd.ranges.lin_vel_x = (-2.5, 2.5)
        twist_cmd.ranges.lin_vel_y = (-2.0, 2.0)
        twist_cmd.ranges.ang_vel_z = (-3.7, 3.7)

    return cfg
