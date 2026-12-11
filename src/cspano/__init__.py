"""CSPano (Cell State Panorama)."""

from ._version import __version__
from .config import FitConfig
from ._core._fit import Snapshot
from ._core._guide import GuideConfig
from ._core._support import SupportConfig
from .fit import fit, refit
from .model import Model
from .ancestry import AncestryTrace
from .plotting import plot_ancestry_composition, plot_ancestry_embedding
from .anndata import prepare_anndata, fit_anndata, fit_h5ad

__all__ = [
    "FitConfig",
    "Snapshot",
    "GuideConfig",
    "SupportConfig",
    "Model",
    "AncestryTrace",
    "plot_ancestry_composition",
    "plot_ancestry_embedding",
    "fit",
    "refit",
    "prepare_anndata",
    "fit_anndata",
    "fit_h5ad",
]
