"""H&E with the nuclei of QuPath 0.5.0 WatershedCellDetection as in Lombardi et al., J Hepatol 2026 (ported to
Python, see profiles/he/qupath_watershed.py): hepatocyte nuclear phenotypes ("he") and the paper's random
forest cell classification ("he_til")."""
from profiles.base import Analysis
from profiles.he.settings import PHENOTYPE_SETTINGS
from profiles.he.run import make_phenotype_run, make_til_run

NAME = "he-qupath"

ANALYSES = {
    "he": Analysis(make_phenotype_run("qupath"), (
        ("um_conversion", "um_conversion", None),
        ("threshold", "he_threshold", (0.01, 1.0, 0.01)),
        ("min_area_um2", "he_min_area", (1, 100, 1)),
        ("max_area_um2", "he_max_area", (50, 1000, 10)),
        ("tissue_od_threshold", "he_tissue_od", (0.01, 1.0, 0.01)),
    ) + PHENOTYPE_SETTINGS),
    # Runs with the "he" settings (the TIL section of the H&E tab has none of its own)
    "he_til": Analysis(make_til_run("qupath"), ()),
}
