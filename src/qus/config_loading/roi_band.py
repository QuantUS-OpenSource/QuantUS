"""The analysis band measured on the ROI screens (Guided / Automatic / Manual ROI), carried to the config step.

The ROI screens measure the band shared by the sample and the reference inside the ROI. It pre-fills the
Custom config form and replaces a probe preset's analysis band (and centre frequency), so the analysis uses
the band the data support.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RoiBand:
    f_min: float       # Hz, lower edge of the band shared by sample and reference
    f_max: float       # Hz, upper edge
    f_center: float    # Hz, midpoint of [f_min, f_max]

    @property
    def is_valid(self) -> bool:
        return bool(np.isfinite(self.f_min) and np.isfinite(self.f_max) and self.f_max > self.f_min)

    @classmethod
    def from_mhz(cls, lo_mhz: float, hi_mhz: float) -> "RoiBand":
        lo, hi = float(lo_mhz) * 1e6, float(hi_mhz) * 1e6
        return cls(f_min=lo, f_max=hi, f_center=(lo + hi) / 2)


def apply_band_to_config(config, band: RoiBand, set_center_frequency: bool = True):
    """Write the band into an RfAnalysisConfig (analysis_freq_band and, by default, center_frequency)."""
    if not band.is_valid:
        raise ValueError("No usable band to apply (the sample and reference bands do not overlap).")
    config.analysis_freq_band = [band.f_min, band.f_max]
    if set_center_frequency:
        config.center_frequency = band.f_center
    return config
