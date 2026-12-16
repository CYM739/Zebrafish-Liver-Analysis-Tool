"""H&E with Cellpose-SAM nuclei instead of QuPath's watershed; phenotype rules, cells, features and classifier
are those of he-qupath, so the two differ only in nucleus detection."""
from profiles.base import Analysis
from profiles.he.settings import PHENOTYPE_SETTINGS
from profiles.he.run import make_phenotype_run, make_til_run

NAME = "he-cpsam"

ANALYSES = {
    "he": Analysis(make_phenotype_run("cpsam"), (
        ("um_conversion", "um_conversion", None),
        ("diameter", "cp_diameter", (0, 150, 1)),
        ("cellprob_threshold", "cp_cellprob_threshold", (-6.0, 6.0, 0.5)),
        ("flow_threshold", "cp_flow_threshold", (0.1, 3.0, 0.1)),
        ("tissue_od_threshold", "he_tissue_od", (0.01, 1.0, 0.01)),
    ) + PHENOTYPE_SETTINGS),
    # Runs with the "he" settings (the TIL section of the H&E tab has none of its own)
    "he_til": Analysis(make_til_run("cpsam"), ()),
}
