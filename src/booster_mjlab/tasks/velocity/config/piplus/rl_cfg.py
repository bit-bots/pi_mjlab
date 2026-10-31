"""RL configuration for the Pi Plus velocity task.

Reuses Booster's PPO + AMP settings unchanged (the algorithm settings do not
depend on the robot); only the experiment name differs.
"""

from pathlib import Path

from booster_mjlab import BOOSTER_MJLAB_SRC_PATH
from booster_mjlab.amp.runners import AmpOnPolicyRunnerCfg
from booster_mjlab.rl.config import RslRlSymmetryCfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import (
    booster_k1_amp_ppo_runner_cfg,
)


# Local .pkl motion directory: the two LAFAN1 source recordings Booster uses for the
# K1 (run2_subject1, walk3_subject2; same 7 segments), retargeted to the Pi Plus
# with the GMR pipeline (ankle-roll-tracking IK config, bvh_to_pi_football_roll.json; v3 = feet-yaw
# offset removed per clip, geom-centre ground fix + 1.5 cm lift). See data/motions/README.md.
PIPLUS_MOTION_DIR = str(
    Path(BOOSTER_MJLAB_SRC_PATH).parent.parent / "data" / "motions" / "lafan_walk_run_v3_inplace"
)


def piplus_amp_ppo_runner_cfg(use_muon: bool = False) -> AmpOnPolicyRunnerCfg:
    cfg = booster_k1_amp_ppo_runner_cfg(use_muon=use_muon)
    cfg.experiment_name = cfg.experiment_name.replace("k1_velocity", "piplus_velocity")
    cfg.dataset_root = PIPLUS_MOTION_DIR
    # Style weight raised from Booster's 0.3 (0.7 was tried first, then settled at 0.5): reward = (1 - w) * task + w * dt *
    # softplus(logit). The discriminator wins easily, so softplus(logit) is small and
    # the style reward was only ~5 % of the task reward at w = 0.3.
    cfg.style_reward_weight = 0.5
    # Sampling weight per clip, in sorted file order: the 7 LAFAN clips, then the
    # 2 walk-in-place clips (170357 is 13 s, 170450 is 197 s). Clips are sampled
    # in proportion to length x weight; 0.4 gives the walk-in-place clips about
    # a quarter of the data.
    cfg.dataset_weights = [1.0] * 7 + [0.4, 0.4]
    return cfg


def piplus_amp_ppo_symmetric_runner_cfg(
    use_muon: bool = False,
) -> AmpOnPolicyRunnerCfg:
    """AMP runner configuration with left/right symmetry data augmentation."""
    cfg = piplus_amp_ppo_runner_cfg(use_muon=use_muon)
    # Same settings as the K1: mirrored samples go into the PPO mini-batch.
    # The mirror loss is on (weight 1.0), as an addition to the augmentation.
    cfg.algorithm.symmetry_cfg = RslRlSymmetryCfg(
        use_data_augmentation=True,
        use_mirror_loss=True,
        mirror_loss_coeff=1.0,
        data_augmentation_func="booster_mjlab.tasks.velocity.mdp.observations:augment_symmetries_piplus",
    )
    cfg.experiment_name = cfg.experiment_name.replace(
        "piplus_velocity_amp", "piplus_velocity_amp_symmetric"
    )
    return cfg
