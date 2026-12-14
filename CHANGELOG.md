# Changelog

All changes relative to the [original repository](https://github.com/dhcl8881/nhri) by dhcl8881.

## [Unreleased] - 2026-12-14 (lower idle memory)

### Added

- N/C tab method `cpsam-v1-main` ("Cellpose-SAM (main, 2D)"): cpsam-v1's N/C analysis and defaults exactly as on main (79e35ca), before z-stacks and the QC pipeline, kept to compare results with the current cpsam-v1. Only its model loading uses the shared cache (same weights, idle unload). Checked identical to main's code on Ctrl-1 (same 202 cells, values and result image). A z-stack is analysed with it only when its layer range is a single layer.

### Changed

- Finished runs are no longer deleted automatically: `app.result_retention_hours` and `app.max_saved_runs` default to 0, which now means no limit (age / number). The UI's recent-runs list still shows the newest 20.
- Cell analyses (the ones that run a neural network) run in a separate model worker process (`model_worker.py`), which keeps its models loaded between jobs and is stopped after `app.model_idle_unload_s` idle seconds. torch, CUDA and the cuDNN/cuBLAS kernels take ~2.5 GB of host memory once a model has run, which a process cannot give back; stopping the worker returns all of it, so the server idles at the same memory as before the first analysis. A worker that crashes fails only its job; the next one starts a new worker. The worker exits by itself if the server goes away. `app.model_worker_process: false` runs analyses in the server process as before. The analysis code moved from `app.py` to `analysis.py`, unchanged, so the worker can import it without the server's state.
- torch, torchvision and cellpose are no longer imported at startup, only by the first cell analysis (`torch_runtime.py`); counting and boundary analyses never load them. The startup GPU/CPU line and the settings JSON's device come from NVML until torch is loaded (same name as torch reports; torch is asked when NVML cannot tell unambiguously). matplotlib is imported on the first SuperPlot. Measured with `scripts/mem_probe.py`: Private Bytes at startup 1401 → 170 MB, threads 30 → 8.
- OpenBLAS (numpy/scipy) runs one thread (`app.blas_threads`): each thread reserved ~29 MB, and BLAS is only used on tiny vectors. PyTorch CPU threads are set explicitly (`app.torch_threads`, `app.torch_interop_threads`; 0 = PyTorch defaults).
- Releasing GPU memory (idle unload, cancel, out of memory) no longer loads torch or initialises CUDA when no model ever ran.

### Unchanged

- Analysis results: every CSV, image, settings JSON and ZIP member of a test set covering all analyses and both profiles is byte-identical before and after.

## [Unreleased] - 2026-12-01 (progress detail, device, refresh notice)

### Added

- The progress bar names the file, series, layer and stage (reading, model loading, segmenting cells / nuclei, linking, measuring, saving), with time in the step, total time, an estimate of the analysis time left and, for cell analysis, the GPU or CPU in use. Uploading shows reading progress too (`tracker.py`).
- A step with no progress for `app.stall_warning_s` (CPU cell analysis: `app.stall_warning_cpu_s`), and for 3x the longest earlier step of its kind, is flagged as very slow or stuck, on the page and in the log. Errors name the file and stage where they happened; running out of GPU memory has its own message.
- The startup window says whether the models run on the GPU or the CPU; the settings JSON records the device.
- A page left open across a server restart shows a "please refresh" notice (it does not reload by itself).
- After uploading, a status line says that the files have been read and the analysis has not started, and how many could not be read. During an analysis it explains how to tell that the page has stopped receiving progress. Upload progress covers only the preview, not the sample table, where a finished progress box was seen to stay on screen (the cause could not be reproduced).

### Unchanged

- Analysis calculations.

## [Unreleased] - 2026-11-30 (z-stacks and sample table)

### Added

- **N/C tab takes Leica z-stacks**: `.lif` files (read with `liffile`) and LAS X export folders zipped into one `.zip`. Pixel size, z step, channel colours and objective come from the Leica metadata (the same XML in both). Plain images still work as before: every upload is read into a stack (`stack.py`), a plain image being a stack of one layer.
- `cpsam-v1` measures z-stacks in 3D: nuclei are linked across layers (`cell.stitch_threshold: 0.25`) and each cell is measured once, in the layer where its nucleus is largest; nuclei largest in the first or last layer are skipped (`n_excluded_stack_end`). Measuring a single layer instead misses most equators: on WT-1 (35 layers, 3 µm apart) layer z20 was the largest section for only 11 of the 86 nuclei it showed, with a median 0.81 of their largest-section area. New per-cell columns `z_layer`, `depth_um`, `n_layers`; new result images: nuclei colour-coded by depth and orthogonal views, for viewing only. Uploading a z-stack switches the method to `cpsam-v1`.
- Sample table after uploading: layers, pixel size, z step, objective, a checkbox to skip an image, and group and larva pre-filled from the name (`app.sample_pattern`), all written to the CSVs (`series`, `group`, `larva`, `layers`, `px_um`, `z_um`). The pixel size from the table (or the Leica file) replaces Advanced Settings' value for that image.
- SuperPlots of the N/C ratio and nuclear area by group and larva (larva medians, group mean of larva medians ± SEM), and `cell_ratio_larvae.csv` with the per-larva medians for statistics elsewhere. Needs `matplotlib`.
- Notes on the acquisition below the table: z step above `app.z_step_max_um` (1 µm), objective NA below `app.objective_na_min` (1.0), unreadable layers, channels whose colour is not blue, green or red.

### Unchanged

- Plain-image N/C results are identical to before (`cpsam-v1` on sample images 4 and 5: same cells, values, crops and result image).

## [Unreleased] - 2026-11-26 (membrane-only cell outline)

### Added

- `cpsam-v1` N/C: option to outline cells from the membrane stain only (`cell.cell_membrane_only`, also a checkbox in Advanced Settings; default off, so results are unchanged). On the new single-plane samples (Ctrl-1–5, bright nuclei, faint membranes), outlining from all channels drew each nucleus plus its glow as the cell: median cell area 43–57 µm², N/C medians 0.49–0.58. From the membrane alone: 135–189 µm² and 0.15–0.20. On sample images 4–6 the N/C medians become 0.198 / 0.217 / 0.189 (dhcl8881: 0.209 / 0.208 / 0.183), with fewer measurable cells (83 / 130 / 123 instead of 125 / 143 / 138), because more cells hold other than exactly one nucleus.

### Fixed

- Advanced Settings: each control has its own column, so they wrap onto new lines instead of squeezing into one row (labels were wrapping one character per line, worst on phones).

## [Unreleased] - 2026-11-17 (single-stain counting)

### Changed

- **Counting takes single-stain images.** Users already split the green and red channels in ImageJ, so the counting tab now has two upload boxes, green (neutrophils) and red (macrophages), instead of one box for the merged bright-field + fluorescence image. Each image keeps the white dashed liver outline. Each file is one row in `counting_summary.csv`, with only its cell type's count.
- An image put in the other color's box is counted as the color it shows, with a short note. It is taken as green or red only when one color clearly dominates (`app.stain_*` in `config.yaml`); merged or unclear images are counted as the box says.
- The counting algorithms are unchanged; `count` gained `cell_types` to count one cell type. The combined tab still takes merged images and counts both types; its results are unchanged (verified on all sample images).
- Counts on single-stain images differ from those on merged images, mainly for macrophages. On the merged image the bright-field background lifts faint red signals above the brightness threshold (V ≥ 50); on the red image the same spots stay below it. Sample images, dhcl8881, merged → single-stain: image 1 macrophages 28 → 23, neutrophils 12 → 13; image 3 macrophages 41 → 29, neutrophils 20 → 17. Not yet checked against manual counts, so it is open which is closer, and whether the thresholds need retuning for single-stain images.

## [Unreleased] - 2026-11-04 (nucleus edge)

### Fixed

- `cpsam-v1` nucleus area: Cellpose's nucleus masks include the blurred glow around each nucleus and were a median 1.28× the area inside the half-maximum brightness edge. Each nucleus is now shrunk to that edge (`cell.nucleus_edge: 0.5`, dev-side). On the sample images the refined nuclei match the half-maximum edge (median 1.01×) and dhcl8881's Hough circles (median 0.98×), and the N/C medians drop from 0.29–0.36 to 0.20–0.24 (dhcl8881: 0.18–0.21).

## [Unreleased] - 2026-10-27 (portable folders)

### Changed

- `start.bat` keeps downloads inside the repo: uv cache (`.uv-cache/`), uv-managed Python (`.python/`), Cellpose models (`models/`) and Hugging Face cache (`.hf/`); all git-ignored (top-level folders only). README explains how to pre-download the model into `models/`. The uv cache shares a drive with `.venv`, so hardlinking works and the "Failed to hardlink" warning is gone. Moving the folder to another drive letter or PC still needs `.venv` rebuilt (`uv sync`).
- `start.bat` sets `UV_PYTHON_PREFERENCE=only-managed`, so Python is always uv's copy in `.python/`, never one installed on the PC.
- Upload preview and results galleries show each image whole, scaled to the gallery's height (custom CSS in `app.py`; Gradio otherwise draws column-wide square tiles, so a wide image showed only its top). The results gallery is 600 px tall; crops scale to fit their tiles. On phones (≤ 640 px wide) the results show one image per row, as a column-wide square.
- On launch the app prints its local and LAN (network) URLs instead of Gradio's startup banner, so other PCs on the network know where to connect. The LAN URL is printed only when `app.server_name` lets other PCs connect (`0.0.0.0`, or the address given).
- Gradio usage analytics are off (`analytics_enabled=False`): no usage reports to Gradio / Hugging Face, and no failing requests on offline PCs.

### Suppressed messages

Hidden on purpose (see the end of `app.py`); everything else is still shown.

| Message | Why it is safe |
| --- | --- |
| `cellpose.vit`: "Could not import CPDINO…" | Optional DINOv3 backbone; the `cpsam` models do not use it. `dinov3` is intentionally not installed. |
| `UserWarning: Sparse invariant checks are implicitly disabled…` | Raised inside Cellpose's flow dynamics on valid tensors; enabling the checks would only slow it down. |
| `httpx` INFO lines (`HTTP Request: …`) | Gradio's own requests to the local server; warnings and errors still show. |

## 2026-10-24 (profiles)

### Added

- **Analysis profiles** (`profiles/`): each is a complete set of algorithms and models. Settings per profile live under `profiles:` in `config.yaml`; `offered_in_app` limits which analyses a profile can be picked for, and tabs with more than one offered profile show a method selector. Every CSV row records the profile, and the `.zip` includes `*_settings.json` with the exact settings used.
  - `dhcl8881` (default): the original author's code (`liver/`, `liver1/`, `cell/`), unchanged. Verified to reproduce the original's counts and every per-cell measurement on all sample images.
  - `cpsam-v1`: the first improved profile (`profiles/cpsam_v1/`), offered in the app for the N/C ratio only:
    - **N/C ratio** by Cellpose-SAM (`cpsam_v2`) cell and nucleus segmentation. N/C denominator set by `nc_denominator` (dev-side, not in the app): `cell` (default) = nucleus ÷ whole cell, `cytoplasm` = nucleus ÷ (cell − nucleus). Quality filters, all adjustable: exclude cells cut off by the image edge, out-of-focus cells, cells without exactly one nucleus, and outlines drawn around the nucleus only. The summary adds the median N/C.
    - **Counting** (dev-only until validated): scale-bar exclusion compares x with the width and y with the height; red uses both hue ranges (0–10, 170–179); green is limited to hues 40–90. Possibly merged cells (≥ 3× the image's median area) are outlined in orange and flagged in the CSV; they are not split.
    - **Boundary** (dev-only until validated): each green region is outlined separately (no lines across the image).
- `cellpose==4.2.1.1` and `scipy` dependencies.

### Changed

- `opencv-python` → `opencv-python-headless` (required by cellpose; both install `cv2`, so they cannot coexist).
- Models load on first use instead of at startup. If the dhcl8881 weights or the Cellpose model are missing, the app still starts and shows a message on the affected analysis.
- `app.py` handles all profiles through one result format (`profiles/base.py`), so adding a profile needs no app changes.
- Shared contour labelling helpers moved from `liver/main.py` to `annotate.py`.
- `dhcl8881` N/C CSV: `cytoplasmic_area_um2` renamed to `cell_area_um2` ("Cell area"), because it is the whole U-Net mask with the nucleus included. Values are unchanged.

## 2026-10-22 (cell IDs, 中/英)

### Added

- **Every detection is numbered and traceable to the CSV.** Result images now carry an ID next to each detected cell (`M1…` macrophages, `N1…` neutrophils, `1…` hepatocytes), and each tab writes two CSVs:
  - `*_summary.csv`: one row per image (counts, or the N/C-ratio means)
  - `*_cells.csv`: one row per detected cell with `cell_id`, `x`, `y`, `result_image` (the highlighted image it appears on), and, for the N/C ratio, `classifier_score` and `crop_image`
- **中文 / English toggle** for the whole UI (`i18n.py`); the default language is set in `config.yaml` → `app.default_language`
- `annotate.py`: a shared ID-label drawing helper; label colour and size are set in `config.yaml` → `annotation`
- `config.yaml` → `app`: server address/port, default language, and result retention time

### Changed

- **`app.py`** rewritten around a single tab builder and a shared run loop. The four tabs are declared in `TABS`/`SETTINGS` instead of ~300 lines of copy-pasted sliders and handlers. The combined tab reuses the boundary and counting steps.
- The N/C ratio CSV no longer mixes an unlabelled average row in with the cells; averages moved to `*_summary.csv`. The CLI writes `test_summary.csv` alongside `test.csv`.
- `cell/main.py`: classification and segmentation now happen in one pass; the U-Net previously ran twice per accepted cell. Results are identical, verified against the previous code on all sample images.
- Analysis modules return warning keys instead of English sentences, so the UI can translate them. Warnings are reworded for end users.
- The HSV hue slider max is 179 (the OpenCV 8-bit hue range; equivalent to the old 255). The "Nucleus roundness" (`hough_param2`) slider max is 1.0, because OpenCV's `HOUGH_GRADIENT_ALT` finds nothing above 1.
- Gallery captions put the result type / cell number first, so they stay readable when truncated on phones.
- CSV files are written as UTF-8 with BOM, so Excel shows non-ASCII file names correctly.
- CLIs run from the repository root (`python -m liver.main ...`). The `liver` CLI always writes to `liver/result/`.

### Fixed

- Concurrent users overwrote each other's result files and CSVs, because every request wrote to the same fixed file names. Each run now gets its own folder, and old folders are removed after `result_retention_minutes`.
- Temporary results and uploads grew without limit; both are now cleaned up after the retention period.
- Startup downloaded ImageNet ResNet18 weights that were immediately overwritten by `save1.pt`, which broke startup on offline machines. `Net(pretrained=False)` is now used for inference.
- On a CUDA machine, the full-image segmentation overlay mixed CPU and GPU tensors; masks are now moved to CPU before drawing.
- `liver1`: removed unused point-sorting code that raised `IndexError` on some inputs, and an unused `boundary_contours` output.
- An even blur kernel value no longer crashes `cv2.GaussianBlur`.
- Removed tracked `__pycache__` files and the unused root `main.py`.

## 2026-04-14

### Added

- **Gradio Web UI** (`app.py`)
  - 4-tab interface: Neutrophil/Macrophage Count, Liver Boundary Detection, Cell N/C Ratio, Combined Mode
  - Single or batch image upload with .tif preview support
  - Interactive results gallery, data tables, and per-image captions with counts
  - Advanced Settings accordion per tab with override sliders for all tunable parameters
  - Download CSV and Download All Results (.zip) buttons on every tab
  - Warning messages when analysis detects nothing (wrong image type, no cells found, etc.)
  - Progress status text showing current processing step per image

- **Configuration system**
  - `config.yaml` — all hardcoded thresholds extracted into a single config file (HSV ranges, contour area minimums, blur kernels, HoughCircles params, model confidence thresholds, um/pixel conversion, etc.)
  - `config.py` — config loader with `get_config()` and `merge_overrides()` for runtime slider overrides without mutating defaults

- **Project packaging** (`pyproject.toml`)
  - uv-managed project with portable Python 3.10
  - Pinned dependency versions (torch 2.11.0+cu126, torchvision 0.26.0+cu126, gradio 6.12.0, etc.)
  - PyTorch CUDA index pinned via `[tool.uv.sources]` — prevents accidental CPU-only torch installation
  - `uv sync` reproduces the exact environment

- **Package init files** — `liver/__init__.py`, `liver1/__init__.py`, `cell/__init__.py` for proper module imports

### Changed

- **`liver/main.py`** — extracted logic into `count_cells(img, config)` function that accepts a BGR array and config dict, returns results dict instead of writing files. Argparse moved inside `__main__` guard. Added early return with warning when liver mask can't be formed (< 3 contour points).

- **`liver/utils.py`** — `greenandred()` and `find()` now accept optional `config` dict for HSV ranges, blur kernel, and contour area threshold instead of hardcoded values. Defaults preserved when config is None.

- **`liver1/main.py`** — extracted logic into `detect_boundary(img, config)` function. Argparse moved inside `__main__` guard. Added early return with warning when no green contours found.

- **`cell/main.py`** — extracted into `load_models(config)` (one-time model loading) and `analyze_cells(img, models, config)`. Models load once at startup, not per request. Argparse moved inside `__main__` guard. Added warnings for "no circles detected" and "no cells passed confidence threshold".

- **`cell/utils.py`** — `mix_circle()` now accepts a BGR numpy array instead of a file path, with all HoughCircles parameters configurable via config dict. `cut()` accepts a pre-padded image array instead of re-reading from disk per circle, and computes boundary limits dynamically from image shape instead of hardcoded 1224.

- **`cell/model.py`**
  - Removed bare `net = Net()` on line 21 that ran at import time (unnecessary model instantiation)
  - Updated `models.resnet18(pretrained=True)` to `models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)` (deprecated parameter fix)
  - Fixed `from resnet import resnet50` to `from cell.resnet import resnet50` (proper package import)

### Not changed

- All analysis algorithms remain identical to the original — same HSV ranges, same contour detection logic, same HoughCircles parameters, same ResNet18 classifier + U-Net segmenter pipeline. No model retraining or algorithmic modifications.
- `cell/resnet.py` — untouched (custom ResNet50 backbone)
- Original CLI usage still works via `if __name__ == '__main__'` blocks
- Model weight files (`save1.pt`, `save_mask.pt`) — unchanged, not included in repo due to GitHub size limits. Place them in `cell/` before running. See README for download link.
- Sample/test images and results — unchanged
