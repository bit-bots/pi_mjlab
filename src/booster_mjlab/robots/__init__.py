from booster_mjlab.robots.booster_k1.k1_constants import (
    K1_ACTION_SCALE,
    get_k1_robot_cfg,
)
from booster_mjlab.robots.booster_k1.k1_parallel_constants import (
    K1_PARALLEL_ACTION_SCALE,
    get_k1_parallel_robot_cfg,
)

from booster_mjlab.robots.piplus.piplus_constants import (
    PIPLUS_ACTION_SCALE,
    get_piplus_robot_cfg,
)

__all__ = (
    "PIPLUS_ACTION_SCALE",
    "get_piplus_robot_cfg",
    "K1_ACTION_SCALE",
    "K1_PARALLEL_ACTION_SCALE",
    "get_k1_robot_cfg",
    "get_k1_parallel_robot_cfg",
)
