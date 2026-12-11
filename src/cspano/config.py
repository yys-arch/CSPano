"""Final-model defaults."""

from dataclasses import dataclass
from ._core._fit import JointConfig


@dataclass(frozen=True)
class FitConfig(JointConfig):
    n_g_basis: int = 64
    kernel_penalty: float = 0.03
    g_magnitude_penalty: float = 0.01
    g_smoothness_penalty: float = 0.005
    local_direction_penalty: float = 0.05
    boundary_penalty: float = 0.02
    max_iterations: int = 2000
    max_backtracks: int = 28
