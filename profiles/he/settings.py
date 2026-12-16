"""Advanced Settings of the H&E phenotype analysis, shared by the he-qupath and he-cpsam profiles."""

PHENOTYPE_SETTINGS = (
    ("cell_expansion_um", "he_cell_expansion", (0.0, 10.0, 0.5)),
    ("hep_min_area_um2", "he_hep_min_area", (1, 100, 1)),
    ("hep_max_eccentricity", "he_hep_max_ecc", (0.5, 1.0, 0.01)),
    ("karyo_ref_area_um2", "he_karyo_ref_area", None),
    ("karyo_diameter_factor", "he_karyo_factor", (1.1, 3.0, 0.05)),
    ("multi_gap_um", "he_multi_gap", (0.0, 5.0, 0.1)),
    ("multi_max_span_um", "he_multi_span", (5, 60, 1)),
    ("mitosis_h_ratio", "he_mitosis_h_ratio", (1.0, 3.0, 0.05)),
    ("mitosis_h_std_ratio", "he_mitosis_h_std", (0.0, 1.0, 0.05)),
    ("mitosis_min_area_um2", "he_mitosis_min_area", (0, 50, 1)),
)
