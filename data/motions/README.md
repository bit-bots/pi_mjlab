# Pi Plus reference motions (same source recordings as Booster's K1 AMP set)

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
  made with `python -m booster_mjlab.scripts.gmr_npz_to_pkl`. This directory is the
  `dataset_root` of the Pi Plus AMP tasks. Mirror and speed augmentation
  (+-10 %, +-20 %) are applied at load time, as for the K1.
