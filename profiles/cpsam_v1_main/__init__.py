"""cpsam-v1's N/C analysis as it was on main (79e35ca): one image at a time, before the z-stack and QC changes.
Kept unchanged so results can be compared with the current cpsam-v1. A z-stack is analysed only when its
layer range in the sample table is a single layer."""
from profiles.base import BOOL, Analysis
from profiles.cpsam_v1_main.cell import cell

NAME = "cpsam-v1-main"

ANALYSES = {
    "cell": Analysis(cell, (
        ("um_conversion", "um_conversion", None),
        ("diameter", "cp_diameter", (0, 150, 1)),
        ("cellprob_threshold", "cp_cellprob_threshold", (-6.0, 6.0, 0.5)),
        ("flow_threshold", "cp_flow_threshold", (0.1, 3.0, 0.1)),
        ("max_nucleus_fraction", "cp_max_nucleus_fraction", (0.5, 1.0, 0.05)),
        ("min_relative_brightness", "cp_min_relative_brightness", (0.0, 1.0, 0.05)),
        ("exclude_border", "cp_exclude_border", BOOL),
        ("cell_membrane_only", "cp_cell_membrane_only", BOOL),
    )),
}
