from mjlab.tasks.registry import register_mjlab_task

from booster_mjlab.amp.config import DEFAULT_AMP_DATASET  # noqa: F401
from booster_mjlab.tasks.velocity.config._amp_wrapper import with_amp_obs_group
from booster_mjlab.tasks.velocity.rl.runner import VelocityAmpOnPolicyRunner

from .env_cfgs import piplus_flat_env_cfg
from .rl_cfg import piplus_amp_ppo_runner_cfg, piplus_amp_ppo_symmetric_runner_cfg

# Discriminator joint features: all leg joints (incl. ankle roll) and the arms.
# The v2 reference is retargeted with the ankle-roll link as the foot IK target
# (bvh_to_pi_football_roll.json), so ankle roll now moves (std 0.19-0.26 rad). With
# the old retarget it was exactly 0 and had to be excluded: a zero-variance feature
# makes the normalizer divide by ~0.01 and lets the discriminator win trivially.
AMP_JOINT_NAMES = (
    r".*_hip_.*",
    r".*_thigh_.*",
    r".*_calf_.*",
    r".*_ankle_.*",
    r".*_shoulder_.*",
    r".*_upper_arm_.*",
    r".*_elbow_.*",
)
AMP_FOOT_SITES = ("l_foot", "r_foot")


def _with_amp_reset_cfg(env_cfg, runner_cfg):
    return with_amp_obs_group(
        env_cfg,
        dataset_root=runner_cfg.dataset_root,
        speed_factor=runner_cfg.speed_factor,
        dataset_weights=runner_cfg.dataset_weights,
        augmentations=runner_cfg.dataset_augmentations,
        include_base_lin_vel=True,
        amp_joint_names=AMP_JOINT_NAMES,
        foot_sites=AMP_FOOT_SITES,
        style_weight=runner_cfg.style_reward_weight,
    )


_AMP_TASKS = {
    # TODO: "Rough-Amp" needs piplus_rough_env_cfg (raises NotImplementedError).
    "Flat-Amp": (piplus_flat_env_cfg, piplus_amp_ppo_runner_cfg),
    # Left/right symmetry data augmentation in PPO (as the K1 "Flat-Amp-DA").
    "Flat-Amp-DA": (piplus_flat_env_cfg, piplus_amp_ppo_symmetric_runner_cfg),
}

for _name, (_env_cfg_fn, _rl_cfg_fn) in _AMP_TASKS.items():
    _rl_cfg = _rl_cfg_fn()
    register_mjlab_task(
        task_id=f"Mjlab-Velocity-{_name}-HighTorque-PiPlus",
        env_cfg=_with_amp_reset_cfg(_env_cfg_fn(), _rl_cfg),
        play_env_cfg=_with_amp_reset_cfg(_env_cfg_fn(play=True), _rl_cfg),
        rl_cfg=_rl_cfg,
        runner_cls=VelocityAmpOnPolicyRunner,
    )
