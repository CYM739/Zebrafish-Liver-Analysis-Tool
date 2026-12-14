"""H&E cell classification with Cellpose-SAM nuclei instead of QuPath's watershed; the cells, features and
random forest classifier are those of he-qupath, so the two differ only in nucleus detection."""
from profiles.base import Analysis
from profiles.he.run import make_run

NAME = "he-cpsam"

ANALYSES = {
    "he": Analysis(make_run("cpsam"), (
        ("um_conversion", "um_conversion", None),
        ("diameter", "cp_diameter", (0, 150, 1)),
        ("cellprob_threshold", "cp_cellprob_threshold", (-6.0, 6.0, 0.5)),
        ("flow_threshold", "cp_flow_threshold", (0.1, 3.0, 0.1)),
        ("cell_expansion_um", "he_cell_expansion", (0.0, 10.0, 0.5)),
        ("tissue_od_threshold", "he_tissue_od", (0.01, 1.0, 0.01)),
    )),
}
