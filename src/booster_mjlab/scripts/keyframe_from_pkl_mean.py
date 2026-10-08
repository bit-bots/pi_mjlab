"""Set the Pi Plus home keyframe to the reference dataset's mean pose.

The action is ``default_joint_pos + scale * action``, so zero action holds the
keyframe. Centering it on the dataset mean puts zero action on the motion
manifold. Averages dof_pos (frame-weighted) over every .pkl in a directory and
its left/right mirror, so the result is exactly antisymmetric (r_X = -l_X), and
rewrites the ``HOME_KEYFRAME`` block in ``piplus_constants.py``.

Usage:
  uv run python -m booster_mjlab.scripts.keyframe_from_pkl_mean [--no-write]
"""

from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np

from booster_mjlab import BOOSTER_MJLAB_SRC_PATH
from booster_mjlab.motion.motion_augmentations import (
    _PIPLUS_INDEX_MAP,
    _PIPLUS_JOINT_NAMES,
    _PIPLUS_SIGN_MAP,
)

CONSTANTS = BOOSTER_MJLAB_SRC_PATH / "robots" / "piplus" / "piplus_constants.py"
DEFAULT_DIR = BOOSTER_MJLAB_SRC_PATH.parent.parent / "data" / "motions" / "lafan_walk_run"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()

    dofs, zs = [], []
    for f in sorted(args.motion_dir.glob("*.pkl")):
        d = pickle.load(f.open("rb"))
        dof = np.asarray(d["dof_pos"], dtype=np.float64)
        dofs.append(dof)
        dofs.append(dof[:, _PIPLUS_INDEX_MAP] * _PIPLUS_SIGN_MAP)  # mirror
        z = np.asarray(d["root_pos"], dtype=np.float64)[:, 2]
        zs += [z, z]
    dof = np.concatenate(dofs)
    mean = dof.mean(axis=0)
    z = float(np.concatenate(zs).mean())
    print(f"{len(dofs) // 2} clips (+ mirrors), {dof.shape[0]} frames, mean root z {z:.4f}")

    lines = [
        "HOME_KEYFRAME = EntityCfg.InitialStateCfg(",
        f"    pos=(0, 0, {z:.4f}),",
        "    joint_pos={",
    ]
    for n, v in zip(_PIPLUS_JOINT_NAMES, mean):
        lines.append(f'        "{n}": {v:.4f},')
    lines += ["    },", '    joint_vel={".*": 0.0},', ")"]
    block = "\n".join(lines)
    print(block)
    if args.no_write:
        return
    text = CONSTANTS.read_text()
    new, n = re.subn(
        r"HOME_KEYFRAME = EntityCfg\.InitialStateCfg\(.*?\n\)", block, text, count=1, flags=re.S
    )
    assert n == 1, "HOME_KEYFRAME block not found"
    CONSTANTS.write_text(new)
    print(f"wrote {CONSTANTS}")


if __name__ == "__main__":
    main()
