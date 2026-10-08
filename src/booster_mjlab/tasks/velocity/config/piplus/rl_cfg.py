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
# with the GMR pipeline (ankle-roll-tracking IK config, bvh_to_pi_football_roll.json). See data/motions/README.md.
PIPLUS_MOTION_DIR = str(
    Path(BOOSTER_MJLAB_SRC_PATH).parent.parent / "data" / "motions" / "lafan_walk_run_v2"
)


def piplus_amp_ppo_runner_cfg(use_muon: bool = False) -> AmpOnPolicyRunnerCfg:
    cfg = booster_k1_amp_ppo_runner_cfg(use_muon=use_muon)
    cfg.experiment_name = cfg.experiment_name.replace("k1_velocity", "piplus_velocity")
    cfg.dataset_root = PIPLUS_MOTION_DIR
    return cfg
