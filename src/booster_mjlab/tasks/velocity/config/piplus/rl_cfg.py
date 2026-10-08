"""RL configuration for the Pi Plus velocity task.

Reuses Booster's PPO + AMP settings unchanged (the algorithm settings do not
depend on the robot); only the experiment name differs.
"""

from pathlib import Path

from booster_mjlab import BOOSTER_MJLAB_SRC_PATH
from booster_mjlab.amp.runners import AmpOnPolicyRunnerCfg
from booster_mjlab.tasks.velocity.config.k1.rl_cfg import (
    booster_k1_amp_ppo_runner_cfg,
)


# Local .pkl motion directory: the two LAFAN1 source recordings Booster uses for the
# K1 (run2_subject1, walk3_subject2; same 7 segments), retargeted to the Pi Plus
# with the GMR pipeline (ankle-roll-tracking IK config, bvh_to_pi_football_roll.json; v3 = feet-yaw
# offset removed per clip, geom-centre ground fix + 1.5 cm lift). See data/motions/README.md.
PIPLUS_MOTION_DIR = str(
    Path(BOOSTER_MJLAB_SRC_PATH).parent.parent / "data" / "motions" / "lafan_walk_run_v3"
)


def piplus_amp_ppo_runner_cfg(use_muon: bool = False) -> AmpOnPolicyRunnerCfg:
    cfg = booster_k1_amp_ppo_runner_cfg(use_muon=use_muon)
    cfg.experiment_name = cfg.experiment_name.replace("k1_velocity", "piplus_velocity")
    cfg.dataset_root = PIPLUS_MOTION_DIR
    # Style weight raised from Booster's 0.3 (0.7 was tried first, then settled at 0.5): reward = (1 - w) * task + w * dt *
    # softplus(logit). The discriminator wins easily, so softplus(logit) is small and
    # the style reward was only ~5 % of the task reward at w = 0.3.
    cfg.style_reward_weight = 0.5
    return cfg
