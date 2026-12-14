"""H&E cell classification as in Lombardi et al., J Hepatol 2026: QuPath 0.5.0 WatershedCellDetection
(ported to Python, see profiles/he/qupath_watershed.py) and the paper's random forest cell classifier."""
from profiles.base import Analysis
from profiles.he.run import make_run

NAME = "he-qupath"

ANALYSES = {
    "he": Analysis(make_run("qupath"), (
        ("um_conversion", "um_conversion", None),
        ("threshold", "he_threshold", (0.01, 1.0, 0.01)),
        ("min_area_um2", "he_min_area", (1, 100, 1)),
        ("max_area_um2", "he_max_area", (50, 1000, 10)),
        ("cell_expansion_um", "he_cell_expansion", (0.0, 10.0, 0.5)),
        ("tissue_od_threshold", "he_tissue_od", (0.01, 1.0, 0.01)),
    )),
}
