# Zebrafish Liver Analysis Tool

Gradio web UI for zebrafish liver microscopy image analysis. Forked from [dhcl8881/nhri](https://github.com/dhcl8881/nhri).

## Setup

```bash
uv sync
```

### Model Weights

**dhcl8881 profile** — download and place in `cell/`:
- `save1.pt` (ResNet18 classifier, ~47MB)
- `save_mask.pt` (U-Net segmenter, ~168MB)

These are available from the [original author's Google Drive](https://github.com/dhcl8881/nhri) (see original repo for link).

**cpsam-v1 profile** — the Cellpose-SAM model (`cpsam_v2`, ~1.15GB) is downloaded on first use: to `models/` in this folder when started with `start.bat`, otherwise to `~/.cellpose/models` (or wherever `CELLPOSE_LOCAL_MODELS_PATH` points). To install it in advance (e.g. for an offline machine), run in this folder:

```bat
set "CELLPOSE_LOCAL_MODELS_PATH=%cd%\models"
uv run python -c "from cellpose import models; models.CellposeModel(pretrained_model='cpsam_v2')"
```

Or copy `models/` from a PC where it has already been downloaded.

The Cellpose code is BSD-licensed, but its pretrained models are trained on CC-BY-NC data: fine for academic research, not for commercial use.

### Run

```bash
uv run python app.py
```
Or double-click `start.bat` on Windows. It keeps everything it downloads (Python, uv cache, Cellpose models) inside this folder; see CHANGELOG (portable folders).

Opens at http://localhost:7860. Server address, port, default UI language (中文 / English) and how long results are kept are set in the `app` section of `config.yaml`.

## Analysis profiles

A profile is a complete set of algorithms and models. Tabs where more than one profile is offered show a method selector; each result CSV records the profile in its `profile` column, and the `.zip` includes `*_settings.json` with every setting used.

| Profile | What it is |
|---|---|
| `dhcl8881` (default) | The original author's algorithms and models, unchanged (`liver/`, `liver1/`, `cell/`). Reproduces earlier results exactly, except that counting now takes single-stain images (see Tabs). |
| `cpsam-v1` | Offered in the app for the N/C ratio only (`offered_in_app`): Cellpose-SAM cell + nucleus segmentation with quality filters. Its N/C values have not yet been validated against manual annotation. Its count and boundary fixes (`profiles/cpsam_v1/`: corrected scale-bar exclusion, both red hue ranges, boundary regions outlined separately, possibly merged cells flagged in orange) stay dev-only until validated. |

Profile settings live under `profiles:` in `config.yaml`; the default profile is `default_profile` and must offer every analysis. `offered_in_app` limits a profile to the listed analyses in the app.

N/C ratio definition (`cpsam-v1`, `cell.nc_denominator`, not shown in the app): `cell` (default) = nucleus ÷ whole cell, `cytoplasm` = nucleus ÷ (cell − nucleus). Both are used in the literature; `cell` counts cytoplasm lying above or below the nucleus. The value used is recorded in `*_settings.json`.

Cell outline (`cpsam-v1`, `cell.cell_membrane_only`, also in Advanced Settings; default off): Cellpose outlines cells from all channels. Where bright nuclei outshine faint membranes it outlines each nucleus plus its glow as the cell; turning this on outlines cells from the membrane stain alone.

Nucleus outline (`cpsam-v1`, `cell.nucleus_edge`, not shown in the app): Cellpose's nucleus masks include the blurred glow around each nucleus, so each one is shrunk to its brightness edge, halfway (`0.5`) between the local background and the nucleus' peak brightness (half maximum).

To add a profile, add a module under `profiles/` that defines `NAME` and `ANALYSES` (see `profiles/base.py`), register it in `profiles/__init__.py`, and add its section to `config.yaml` and its labels to `i18n.py`.

## Tabs

1. **Neutrophil / Macrophage Count** — counts neutrophils in green images and macrophages in red images (the single-stain channels exported from ImageJ), inside the white dashed liver outline drawn on each image. An image put in the other color's box is counted as the color it shows, with a note.
2. **Liver Boundary Detection** — detects liver outline from green fluorescence
3. **Cell N/C Ratio** — nuclear-to-cytoplasmic area ratio (`dhcl8881`: ResNet18 + U-Net; `cpsam-v1`: Cellpose-SAM). Also takes z-stacks (see below).
4. **Combined** — boundary detection + counting of both cell types in one pass, on merged images

### Z-stacks and the sample table (Cell N/C Ratio)

Besides plain images, the N/C tab takes Leica LAS X files: `.lif`, and LAS X export folders zipped into one `.zip` (per-channel `*_z00_ch00.tif` files, or `*_z00_overlay.tif` RGB files, plus `MetaData/<series>.xml`). `stack.py` reads every upload into a stack, one per image series (named after the file when it holds one series, else after the file and series, or the export folder); a plain image is a stack of one layer, so it is analyzed exactly as before. Leica channels are placed by their display colour (LUT): blue, green or red; other colours are not used. 16-bit data is scaled to 8 bits by its full range, as LAS X exports it.

After uploading, a table lists every image: layers, pixel size, z step and objective (read from the Leica metadata), a checkbox to skip an image, and group and larva, pre-filled from the name (`app.sample_pattern`, e.g. `WT-1` → `WT`, `1`) and editable. An empty pixel size uses Advanced Settings' value. Below the table, plain-language notes flag a z step coarser than `app.z_step_max_um` (1 µm) or an objective NA below `app.objective_na_min` (1.0), unreadable layers and unused channels.

Z-stacks need `cpsam-v1` (an `Analysis` with `stacks=True`); uploading one selects it. Each layer is segmented as a plain image, the nuclei are linked across layers (Cellpose `stitch3D`, `cell.stitch_threshold`), and each cell is measured once, in the layer where its nucleus is largest (its equator). A nucleus largest in the first or last layer may extend beyond the stack and is skipped. Results add a depth-coded max projection of the nuclei and orthogonal views (XY / XZ / YZ, depth true to scale), both for viewing only; the main result image is the max projection with each measured cell outlined from its own layer, and each cell crop shows its layer.

### SuperPlots (Cell N/C Ratio)

Each run draws two SuperPlots ([Lord et al. 2020](https://doi.org/10.1083/jcb.202001064)), of the N/C ratio and of the nuclear area: every cell as a dot, each larva's median as a circle (larva name above its column), and per group the mean of the larva medians ± SEM, so the larva is the unit of replication. A blank larva counts each image as its own larva; a blank group is shown as `Ungrouped`. Images sharing a group and larva are pooled. Figure text is English, for papers. `cell_ratio_larvae.csv` holds the per-larva values (`group`, `larva`, `n_cells`, `median_nc_ratio`, `median_nuclear_area_um2`) for statistics elsewhere; the tool runs no tests.

## Output files

Every detected cell is numbered on the result image, and the same number appears in the CSV. All rows start with `profile`, `filename`; in the N/C tab followed by `series` (image name, when one file holds several), `group`, `larva`, and in the summary `layers`, `px_um`, `z_um`.

| Tab | Profile | `*_summary.csv` (one row per image) | `*_cells.csv` (one row per cell) |
|---|---|---|---|
| Count / Combined | `dhcl8881` | `neutrophil_count` (green images), `macrophage_count` (red images); Combined: both | `result_image`, `cell_type`, `cell_id` (`M1`… / `N1`…), `x`, `y`, `area_px` |
| Cell N/C Ratio | `dhcl8881` | `n_candidates`, `n_cells`, mean of each measurement | `result_image`, `cell_id`, `x`, `y`, `radius_px`, `nuclear_area_um2` (Hough circle πr²), `cell_area_um2`*, `nc_ratio` (nucleus ÷ whole cell), `classifier_score`, `crop_image` |
| Cell N/C Ratio | `cpsam-v1` | `n_segmented`, `n_cells`, `n_excluded_*` per quality filter (z-stacks add `n_excluded_stack_end`), means, `median_nc_ratio` | `result_image`, `cell_id`, `x`, `y`, z-stacks: `z_layer`, `depth_um`, `n_layers` (layers holding the nucleus); `cell_area_um2`, `nuclear_area_um2`, `cytoplasmic_area_um2` (cell − nucleus), `nc_ratio` (per `nc_denominator`), `crop_image` |

\* The whole U-Net mask, nucleus included. Earlier versions named this column `cytoplasmic_area_um2`; the values are unchanged.

`x`, `y` are pixel coordinates in the original image. `result_image` / `crop_image` are file names inside the downloaded `.zip`.

## Command line

The original (`dhcl8881`) scripts run from the repository root, e.g. `uv run python -m liver.main --mix_dir liver/1/1_channel_mix.tif` (also `liver1.main`, `cell.main`).

---

# 斑馬魚肝臟細胞程式 (Original)
1. cell資料夾內為肝臟細胞核值比計算
1. liver資料夾內為neutrophils和macrophage數量計算
1. liver1資料夾內為肝臟細胞範圍偵測

