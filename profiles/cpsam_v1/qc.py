"""Schema-driven, toggleable QC pipeline for Cellpose-SAM cell N/C analysis.

Every QC gate is evaluated independently (no short-circuiting) so diagnostic tools
and ablation benchmarks can see all failing criteria per cell, while only enabled
gates determine whether a candidate cell is kept.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

# Canonical gate order for primary exclusion reporting (matches legacy summary order)
GATE_ORDER: tuple[str, ...] = (
    "border",
    "brightness",
    "coverage",
    "nuclei_count",
    "nucleus_fraction",
    "stack_end",
)

# Maps each gate name to its summary counter key
_GATE_TO_SUMMARY_KEY: dict[str, str] = {
    "border": "n_excluded_edge",
    "brightness": "n_excluded_brightness",
    "coverage": "n_excluded_coverage",
    "nuclei_count": "n_excluded_nucleus",
    "nucleus_fraction": "n_excluded_nucleus_only",
    "stack_end": "n_excluded_stack_end",
}


@dataclass(frozen=True)
class CellQCConfig:
    """Validated configuration for all toggleable 3D-tracking and QC-filter steps."""

    # Stage 2: 3D tracking & measurement toggles + parameters
    bridge_z_gaps: bool = True
    stitch_max_z_gap: int = 1
    focus_weighted_equator: bool = True
    focus_weight: float = 0.5
    split_z_multinuc: bool = True
    max_multinuc_z_um: float | None = 3.0
    use_membrane_ring: bool = True
    membrane_ring_px: int = 5

    # Stage 3: Filter QC gate toggles + parameters
    exclude_border: bool = True
    qc_brightness: bool = True
    min_relative_brightness: float = 0.3
    brightness_reference_percentile: float = 75.0
    qc_coverage: bool = True
    min_cyto_coverage: float = 0.25
    cyto_bg_sigma: float = 2.0
    qc_nuclei_count: bool = True
    min_nuclei_per_cell: int = 1
    max_nuclei_per_cell: int = 4
    qc_nucleus_fraction: bool = True
    max_nucleus_fraction: float = 0.9
    exclude_stack_end: bool = True

    def __post_init__(self) -> None:
        if self.stitch_max_z_gap < 0:
            raise ValueError(f"stitch_max_z_gap must be >= 0, got {self.stitch_max_z_gap}")
        if self.focus_weight < 0:
            raise ValueError(f"focus_weight must be >= 0, got {self.focus_weight}")
        if self.max_multinuc_z_um is not None and self.max_multinuc_z_um < 0:
            raise ValueError(f"max_multinuc_z_um must be >= 0 or None, got {self.max_multinuc_z_um}")
        if self.membrane_ring_px < 0:
            raise ValueError(f"membrane_ring_px must be >= 0, got {self.membrane_ring_px}")
        if not (0.0 <= self.min_relative_brightness <= 1.0):
            raise ValueError(f"min_relative_brightness must be in [0, 1], got {self.min_relative_brightness}")
        if not (0.0 <= self.brightness_reference_percentile <= 100.0):
            raise ValueError(
                f"brightness_reference_percentile must be in [0, 100], got {self.brightness_reference_percentile}"
            )
        if not (0.0 <= self.min_cyto_coverage <= 1.0):
            raise ValueError(f"min_cyto_coverage must be in [0, 1], got {self.min_cyto_coverage}")
        if self.cyto_bg_sigma < 0:
            raise ValueError(f"cyto_bg_sigma must be >= 0, got {self.cyto_bg_sigma}")
        if self.min_nuclei_per_cell < 1:
            raise ValueError(f"min_nuclei_per_cell must be >= 1, got {self.min_nuclei_per_cell}")
        if self.max_nuclei_per_cell < self.min_nuclei_per_cell:
            raise ValueError(
                f"max_nuclei_per_cell ({self.max_nuclei_per_cell}) < min_nuclei_per_cell ({self.min_nuclei_per_cell})"
            )
        if not (0.0 < self.max_nucleus_fraction <= 1.0):
            raise ValueError(f"max_nucleus_fraction must be in (0, 1], got {self.max_nucleus_fraction}")

    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any]) -> "CellQCConfig":
        """Build a validated CellQCConfig from a flat profile config dict."""
        max_z = cfg.get("max_multinuc_z_um", 3.0)
        return cls(
            bridge_z_gaps=bool(cfg.get("bridge_z_gaps", True)),
            stitch_max_z_gap=int(cfg.get("stitch_max_z_gap", 1)),
            focus_weighted_equator=bool(cfg.get("focus_weighted_equator", True)),
            focus_weight=float(cfg.get("focus_weight", 0.5)),
            split_z_multinuc=bool(cfg.get("split_z_multinuc", True)),
            max_multinuc_z_um=None if max_z is None else float(max_z),
            use_membrane_ring=bool(cfg.get("use_membrane_ring", True)),
            membrane_ring_px=int(cfg.get("membrane_ring_px", 5)),
            exclude_border=bool(cfg.get("exclude_border", True)),
            qc_brightness=bool(cfg.get("qc_brightness", True)),
            min_relative_brightness=float(cfg.get("min_relative_brightness", 0.3)),
            brightness_reference_percentile=float(cfg.get("brightness_reference_percentile", 75.0)),
            qc_coverage=bool(cfg.get("qc_coverage", True)),
            min_cyto_coverage=float(cfg.get("min_cyto_coverage", 0.25)),
            cyto_bg_sigma=float(cfg.get("cyto_bg_sigma", 2.0)),
            qc_nuclei_count=bool(cfg.get("qc_nuclei_count", True)),
            min_nuclei_per_cell=int(cfg.get("min_nuclei_per_cell", 1)),
            max_nuclei_per_cell=int(cfg.get("max_nuclei_per_cell", 4)),
            qc_nucleus_fraction=bool(cfg.get("qc_nucleus_fraction", True)),
            max_nucleus_fraction=float(cfg.get("max_nucleus_fraction", 0.9)),
            exclude_stack_end=bool(cfg.get("exclude_stack_end", True)),
        )

    @property
    def effective_z_gap(self) -> int:
        return self.stitch_max_z_gap if self.bridge_z_gaps else 0

    @property
    def effective_focus_weight(self) -> float:
        return self.focus_weight if self.focus_weighted_equator else 0.0

    @property
    def effective_ring_px(self) -> int:
        return self.membrane_ring_px if self.use_membrane_ring else 0


@dataclass(frozen=True)
class GateResult:
    """Outcome of a single QC gate on one candidate cell."""

    name: str
    enabled: bool
    passed: bool
    value: float | int | bool
    threshold: float | int | bool | str


@dataclass(frozen=True)
class CellCandidate:
    """All pre-QC measurements for one candidate cell (or Z-split cell cluster)."""

    label: int
    z: int
    cy: float
    cx: float
    nids: tuple[int, ...]
    cell_px: int
    nuclear_px: int
    n_layers: int
    brightness: float
    coverage: float
    on_border: bool
    at_stack_end: bool
    bg_median: float
    bg_mad: float
    signal_floor: float

    @property
    def n_nuclei(self) -> int:
        return len(self.nids)

    @property
    def nucleus_fraction(self) -> float:
        return self.nuclear_px / max(self.cell_px, 1)


@dataclass(frozen=True)
class EvaluatedCandidate:
    """A candidate cell paired with every gate's evaluation and final keep/exclude verdict."""

    candidate: CellCandidate
    gates: dict[str, GateResult]
    kept: bool
    primary_exclusion: str | None
    failed_gates: tuple[str, ...]


def evaluate_candidate(
    cand: CellCandidate,
    qc: CellQCConfig,
    min_brightness: float,
    single: bool,
) -> EvaluatedCandidate:
    """Evaluate all QC gates independently without short-circuiting."""
    # When user sets min_relative_brightness=0 via UI slider, treat brightness gate as satisfied
    brightness_enabled = qc.qc_brightness and qc.min_relative_brightness > 0.0
    coverage_enabled = qc.qc_coverage and qc.min_cyto_coverage > 0.0
    stack_end_enabled = (not single) and qc.exclude_stack_end

    gates: dict[str, GateResult] = {
        "border": GateResult(
            name="border",
            enabled=qc.exclude_border,
            passed=not cand.on_border,
            value=cand.on_border,
            threshold=False,
        ),
        "brightness": GateResult(
            name="brightness",
            enabled=brightness_enabled,
            passed=cand.brightness >= min_brightness,
            value=round(cand.brightness, 3),
            threshold=round(min_brightness, 3),
        ),
        "coverage": GateResult(
            name="coverage",
            enabled=coverage_enabled,
            passed=cand.coverage >= qc.min_cyto_coverage,
            value=round(cand.coverage, 4),
            threshold=qc.min_cyto_coverage,
        ),
        "nuclei_count": GateResult(
            name="nuclei_count",
            enabled=qc.qc_nuclei_count,
            passed=qc.min_nuclei_per_cell <= cand.n_nuclei <= qc.max_nuclei_per_cell,
            value=cand.n_nuclei,
            threshold=f"{qc.min_nuclei_per_cell}..{qc.max_nuclei_per_cell}",
        ),
        "nucleus_fraction": GateResult(
            name="nucleus_fraction",
            enabled=qc.qc_nucleus_fraction,
            passed=cand.nucleus_fraction <= qc.max_nucleus_fraction,
            value=round(cand.nucleus_fraction, 4),
            threshold=qc.max_nucleus_fraction,
        ),
        "stack_end": GateResult(
            name="stack_end",
            enabled=stack_end_enabled,
            passed=not cand.at_stack_end,
            value=cand.at_stack_end,
            threshold=False,
        ),
    }

    failed = tuple(name for name in GATE_ORDER if gates[name].enabled and not gates[name].passed)
    return EvaluatedCandidate(
        candidate=cand,
        gates=gates,
        kept=len(failed) == 0,
        primary_exclusion=failed[0] if failed else None,
        failed_gates=failed,
    )


def summarize_exclusions(evaluated: list[EvaluatedCandidate], single: bool) -> dict[str, int]:
    """Compute primary exclusion counts (backward-compatible) plus split brightness/coverage counts."""
    counts: dict[str, int] = {
        "n_excluded_edge": 0,
        "n_excluded_dim": 0,
        "n_excluded_brightness": 0,
        "n_excluded_coverage": 0,
        "n_excluded_nucleus": 0,
        "n_excluded_nucleus_only": 0,
    }
    if not single:
        counts["n_excluded_stack_end"] = 0

    for item in evaluated:
        if item.primary_exclusion is None:
            continue
        key = _GATE_TO_SUMMARY_KEY[item.primary_exclusion]
        counts[key] += 1
        if item.primary_exclusion in ("brightness", "coverage"):
            counts["n_excluded_dim"] += 1
    return counts


def independent_gate_failures(evaluated: list[EvaluatedCandidate]) -> dict[str, int]:
    """Count how many candidates failed each gate independently (ignoring short-circuit order)."""
    return {
        name: sum(1 for item in evaluated if not item.gates[name].passed)
        for name in GATE_ORDER
    }
