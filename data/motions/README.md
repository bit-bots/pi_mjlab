# Pi Plus reference motions

The Pi Plus AMP tasks use clips from two sources:

* 7 clips cut from two LAFAN1 recordings (same source recordings as Booster's K1 AMP set).
* 2 walk-in-place clips from in-house data of the Hamburg Bit-Bots. They are cleared for publication.

**License of the LAFAN1 clips.** The LAFAN1 dataset (Ubisoft La Forge) has the license CC BY-NC-ND 4.0
(attribution, non-commercial, no derivatives). The clips below are retargets of LAFAN1 recordings. Check that
this fits your use before you copy or redistribute them. See
<https://github.com/ubisoft/ubisoft-laforge-animation-dataset>.

## LAFAN1 clips

Booster's K1 AMP dataset (`whirlwind-ams/lafan_locomotion_k1`) has 7 clips cut from
two LAFAN1 recordings. The frame ranges below were recovered by matching the K1
clips' root speed profile against the raw LAFAN1 BVH hips (correlation 0.98-0.996,
exact durations), then retargeted to the Pi Plus with our GMR pipeline
(`BeyondMimic/GMR/scripts/gmr_retarget.py`, the verified Pi Plus MJCF).

| clip | LAFAN1 file | frames [start, end) | duration |
|---|---|---|---|
| run2_subject1_05 | run2_subject1.bvh | 2777 - 3845 | 35.6 s |
| run2_subject1_06 | run2_subject1.bvh | 5376 - 6046 | 22.3 s |
| run2_subject1_07 | run2_subject1.bvh | 6046 - 7301 | 41.8 s |
| walk3_subject2_01 | walk3_subject2.bvh | 2433 - 2903 | 15.7 s |
| walk3_subject2_02 | walk3_subject2.bvh | 3639 - 5971 | 77.7 s |
| walk3_subject2_03 | walk3_subject2.bvh | 6030 - 6346 | 10.5 s |
| walk3_subject2_04 | walk3_subject2.bvh | 6346 - 7344 | 33.3 s |

* `gmr_npz/`: GMR retarget output (qpos, xml, fps 30).
* `lafan_walk_run/`: the same clips as `.pkl` (fps, root_pos, root_rot xyzw, dof_pos),
  made with `python -m pi_mjlab.scripts.gmr_npz_to_pkl`. This directory is the
  `dataset_root` of the Pi Plus AMP tasks. Mirror and speed augmentation
  (+-10 %, +-20 %) are applied at load time, as for the K1.

## In-house walk-in-place clips

`lafan_walk_run_v3_inplace/` has the 7 clips above and 2 more clips, in the same `.pkl` format:

| clip | frames at 30 fps | duration |
|---|---|---|
| walk_in_place_170357 | 392 | 13.1 s |
| walk_in_place_170450 | 5915 | 197.2 s |

The robot walks on the spot in both clips (the root ends less than 0.25 m from its start position). The training
gives each of these clips a sampling weight of 0.4. They give the policy examples of stepping in place.

## Which directory is used

* `lafan_walk_run_v3_inplace/`: used by both Pi Plus tasks (`PIPLUS_MOTION_DIR` in
  `src/pi_mjlab/tasks/velocity/config/piplus/rl_cfg.py`).
* `lafan_walk_run_v3/`: the 7 LAFAN1 clips of the third retarget revision, without the in-house clips.
* `lafan_walk_run/`, `lafan_walk_run_v2/`, `gmr_npz_v2/`, `gmr_npz_v3/`: the first and second retarget revisions and
  the intermediate GMR outputs of the revisions. The tasks do not use them. They are here to reproduce the data.
