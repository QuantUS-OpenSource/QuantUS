"""A reference for every image of a stack (Clarius): the reference captures whose rf.yml acquisition settings
match the image's.

Settings compared: CLARIUS_COMPARED_SETTINGS (probe: hd = hd3, see CLARIUS_PROBE_VERSION_ALIASES; transmit frequency / pulse, imaging / focal depth, auto gain,
MLA, TGC, sampling rate, delay samples, receive filter). All must be identical except a small tolerance on the
numbers Clarius sets slightly differently from capture to capture (NUMERIC_TOLERANCE: e.g. 99.60 vs 100.20 mm
imaging depth, 4.07 vs 4.06 MHz). Of the matching reference sets, the one nearest the image in the folder tree is
used (e.g. the patient's own reference folder), so the organisation of the folders does not matter.

A reference set = the captures with identical settings in one folder (e.g. Reference/capture_1..5): averaged
together by the scan loader, which needs them all the same size.
"""

import os
import re
import tarfile
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from engines.qus.quantus.image_loading.utc_loaders.clarius_rf.parser import (
    CLARIUS_COMPARED_SETTINGS, _setting_text, clarius_rf_settings, clarius_setting_equal,
)

NUMERIC_TOLERANCE = {"imaging depth": 1.0, "focal depth": 1.0, "transmit frequency": 0.05}   # mm, mm, MHz
SUMMARY_KEYS = ("probe", "imaging depth", "focal depth", "transmit frequency")

# folder names that mark reference captures when the references sit inside the image stack folder
_REFERENCE_WORD = re.compile(r"^(ref|refs|reference|references|phantom|phantoms)\d*$", re.IGNORECASE)


def is_reference_named(path, root) -> bool:
    """A folder between root and the capture is named like a reference (Reference, Ref, Reference_L1Phantom,
    'phantom', ...): split into words at non-letters / digits; 'Sample_S1Phantom' is not one."""
    try:
        parts = Path(path).resolve().relative_to(Path(root).resolve()).parts[:-1]
    except ValueError:
        parts = Path(path).parts[:-1]
    for part in parts:
        if any(_REFERENCE_WORD.match(w) for w in re.split(r"[^A-Za-z0-9]+", part) if w):
            return True
    return False


def _number(value) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"[-+]?\d*\.?\d+", str(value)) if value is not None else None
    return float(m.group()) if m else None


_SETTINGS_CACHE: Dict[str, dict] = {}


def capture_settings(path) -> dict:
    """rf.yml settings of a capture (*_rf.raw or .tar). A .tar is read without extracting it when it is not
    extracted yet."""
    key = os.path.normcase(os.path.abspath(str(path)))
    if key in _SETTINGS_CACHE:
        return _SETTINGS_CACHE[key]
    p = Path(path)
    if p.suffix.lower() == ".tar" and not p.with_name(p.stem + "_extracted").is_dir():
        with tarfile.open(p) as tar, tempfile.TemporaryDirectory() as tmp:
            ymls = [m for m in tar.getmembers() if m.isfile() and m.name.endswith("rf.yml")]
            if len(ymls) != 1:
                raise FileNotFoundError(f"Expected exactly 1 rf.yml in {p.name}, found {len(ymls)}")
            with open(Path(tmp) / "x_rf.yml", "wb") as f:
                f.write(tar.extractfile(ymls[0]).read())
            settings = clarius_rf_settings(tmp)
    else:
        settings = clarius_rf_settings(str(p))
    _SETTINGS_CACHE[key] = settings
    return settings


def setting_matches(key: str, sample: dict, reference: dict) -> bool:
    """One compared setting agrees (within NUMERIC_TOLERANCE for the numbers)."""
    a, b = sample.get(key), reference.get(key)
    if key in NUMERIC_TOLERANCE:
        x, y = _number(a), _number(b)
        if x is not None and y is not None:
            return abs(x - y) <= NUMERIC_TOLERANCE[key] + 1e-9
    return clarius_setting_equal(key, a, b)


def differences(sample: dict, reference: dict) -> List[str]:
    """The settings that differ (beyond NUMERIC_TOLERANCE for the numbers), one line each."""
    return [f"{k}: image {_setting_text(sample.get(k))}, reference {_setting_text(reference.get(k))}"
            for k in CLARIUS_COMPARED_SETTINGS if not setting_matches(k, sample, reference)]


def closeness(sample: dict, reference: dict) -> Tuple[int, float]:
    """(how many settings differ, how far the numbers are apart in tolerances): smaller = closer."""
    far = 0.0
    for k, tol in NUMERIC_TOLERANCE.items():
        x, y = _number(sample.get(k)), _number(reference.get(k))
        if x is not None and y is not None:
            far += abs(x - y) / tol
    return len(differences(sample, reference)), far


def settings_summary(settings: dict) -> str:
    probe = settings.get("probe")
    probe = probe.get("version") if isinstance(probe, dict) else probe
    return (f"probe {probe}, depth {_setting_text(settings.get('imaging depth'))}, focus "
            f"{_setting_text(settings.get('focal depth'))}, {_setting_text(settings.get('transmit frequency'))}")


@dataclass
class ReferenceSet:
    folder: Path
    captures: List[Path]
    settings: dict
    differences: List[str] = field(default_factory=list)   # filled for one image (best_for / ranked)

    def label(self, root: Optional[Path] = None) -> str:
        try:
            name = str(self.folder.resolve().relative_to(Path(root).resolve())) if root else str(self.folder)
        except ValueError:
            name = str(self.folder)
        n = len(self.captures)
        return f"{name or '.'} ({n} capture{'s' if n != 1 else ''})"


def _set_folder(capture: Path) -> Path:
    """The folder a capture belongs to as a reference set: a capture folder (one *_rf.raw in it) belongs to its
    parent (Reference/capture_1 -> Reference); a .tar or a file among others to its own folder."""
    if capture.suffix.lower() == ".tar":
        return capture.parent
    if len(list(capture.parent.glob("*_rf.raw"))) == 1:
        return capture.parent.parent
    return capture.parent


def _shared_depth(a: Path, b: Path) -> int:
    pa, pb = Path(os.path.abspath(a)).parts, Path(os.path.abspath(b)).parts
    n = 0
    for x, y in zip(pa, pb):
        if os.path.normcase(x) != os.path.normcase(y):
            break
        n += 1
    return n


class ReferenceLibrary:
    """Every reference capture given, grouped into reference sets (same folder, identical settings)."""

    def __init__(self, captures: Sequence, progress: Optional[Callable[[int, int], None]] = None):
        self.sets: List[ReferenceSet] = []
        self.unreadable: Dict[str, str] = {}      # capture -> why its settings could not be read
        groups: Dict[tuple, ReferenceSet] = {}
        captures = [Path(c) for c in captures]
        for i, c in enumerate(captures):
            if progress:
                progress(i, len(captures))
            try:
                s = capture_settings(c)
            except Exception as e:
                self.unreadable[str(c)] = str(e)
                continue
            key = (os.path.normcase(str(_set_folder(c))), repr(sorted(s.items(), key=lambda kv: kv[0])))
            if key not in groups:
                groups[key] = ReferenceSet(_set_folder(c), [], s)
            groups[key].captures.append(c)
        self.sets = list(groups.values())

    @property
    def n_captures(self) -> int:
        return sum(len(s.captures) for s in self.sets)

    def ranked(self, image_settings: dict) -> List[ReferenceSet]:
        """Every reference set, closest first, with its differences from the image."""
        out = [ReferenceSet(s.folder, s.captures, s.settings, differences(image_settings, s.settings))
               for s in self.sets]
        return sorted(out, key=lambda s: closeness(image_settings, s.settings))

    def best_for(self, image, image_settings: dict) -> Optional[ReferenceSet]:
        """The matching reference set nearest the image in the folder tree (then the closest settings, then the
        most captures); None when none matches."""
        ok = [s for s in self.ranked(image_settings) if not s.differences]
        if not ok:
            return None
        return max(ok, key=lambda s: (max(_shared_depth(image, c) for c in s.captures),
                                      -closeness(image_settings, s.settings)[1], len(s.captures)))
