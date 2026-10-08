"""Convert GMR retarget output (BeyondMimic/GMR/scripts/gmr_retarget.py npz with
``qpos`` (T, 7+DOF: xyz, quat wxyz, joints), ``xml`` and ``fps``) into the .pkl
motion format the AMP loader reads (fps, root_pos, root_rot xyzw, dof_pos).

Usage:
  uv run python -m booster_mjlab.scripts.gmr_npz_to_pkl --input-dir DIR --output-dir DIR
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def convert(npz_path: Path, out_path: Path) -> tuple[int, float]:
    data = np.load(npz_path, allow_pickle=True)
    qpos = np.asarray(data["qpos"], dtype=np.float32)
    fps = float(data["fps"])
    quat_wxyz = qpos[:, 3:7]
    payload = {
        "fps": fps,
        "root_pos": qpos[:, 0:3].copy(),
        "root_rot": quat_wxyz[:, [1, 2, 3, 0]].copy(),  # wxyz -> xyzw
        "dof_pos": qpos[:, 7:].copy(),
        "local_body_pos": None,
        "link_body_list": None,
    }
    with out_path.open("wb") as f:
        pickle.dump(payload, f)
    return qpos.shape[0], fps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for npz in sorted(args.input_dir.glob("*.npz")):
        n, fps = convert(npz, args.output_dir / f"{npz.stem}.pkl")
        print(f"{npz.stem}: {n} frames @ {fps:g} fps")


if __name__ == "__main__":
    main()
