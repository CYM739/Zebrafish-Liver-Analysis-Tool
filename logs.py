"""Logging setup shared by the server (app.py) and the model worker process (model_worker.py)."""
import logging
import warnings


def configure_logging():
    logging.basicConfig(level=logging.INFO)
    # Deliberately hidden log noise; keep in sync with CHANGELOG.md ("Suppressed messages").
    # cpsam does not use the optional CPDINO (DINOv3) backbone.
    logging.getLogger("cellpose.vit").addFilter(lambda r: "CPDINO" not in r.getMessage())
    # Cellpose's own sparse tensors are valid; the invariant checks only cost speed.
    warnings.filterwarnings("ignore", message="Sparse invariant checks")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # Gradio's internal HTTP requests
