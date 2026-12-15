"""Image stack: every image file in a folder (and its subfolders), gone through one by one to draw an ROI on each.

References: one reference for every image (the files chosen), or, for Clarius data, a reference per image from
a reference library (reference_match.py): every capture in the reference folder(s) is read, and each image gets
the reference set whose rf.yml settings match its own (the nearest one in the folder tree). The reference folder
may be the stack folder itself (or contain it): then the captures in folders named like references (Reference,
Ref, Phantom, ...) are the references and the others the images. An image with no matching reference gets one
chosen by hand when it is reached (stack_bar.ReferenceChoiceDialog), or is skipped.

Each image's ROI is saved next to it, as the ROI pages already do; a CSV log in the stack folder (STACK_LOG_NAME)
records, for every image, its status (done with its ROI file / skipped with a note / pending) and the reference
used, so a pass can be stopped and resumed later. No Qt here: the stack bar (stack_bar.py) and the application
controller drive it.
"""

import csv
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence

STACK_LOG_NAME = "QuantUS_ROI_log.csv"
LOG_FIELDS = ("image", "status", "roi_file", "roi_method", "reference", "reference_by", "note", "updated")

PENDING, DONE, SKIPPED = "pending", "done", "skipped"
STATUSES = (PENDING, DONE, SKIPPED)
BY_MATCH, BY_USER, BY_FIXED = "settings match", "chosen by hand", "one reference for all"


def _norm(p) -> str:
    return os.path.normcase(os.path.abspath(str(p)))


# ROI files QuantUS names itself (roi_file_path: <kind>ROI_<date>-<time>[_n].pkl); only these are ever removed
QUANTUS_ROI_NAME = re.compile(r"(Guided|Automatic|Manual)ROI_\d{8}-\d{6}(_\d+)?\.pkl", re.IGNORECASE)


def discard_roi_file(path) -> List[str]:
    """Send an ROI file QuantUS wrote (and the .mat saved with it) to the Recycle Bin. A file with any other name
    (loaded, or named by hand) is left alone. Returns the files removed; a failure is logged, not raised."""
    p = Path(path)
    if not QUANTUS_ROI_NAME.fullmatch(p.name) or not p.is_file():
        return []
    removed = []
    for f in (p, p.with_suffix(".mat")):
        if f.is_file():
            try:
                move_to_recycle_bin(f)
                removed.append(str(f))
            except OSError as e:
                logging.warning(f"Could not remove the replaced ROI file {f}: {e}")
    return removed


def move_to_recycle_bin(path) -> None:
    """Move a file to the Recycle Bin (Windows: restorable from there); elsewhere send2trash if installed, else the
    file is deleted. Raises OSError on failure."""
    path = os.path.abspath(str(path))
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                        ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_uint16), ("fAnyOperationsAborted", wintypes.BOOL),
                        ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]
        FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
        op = SHFILEOPSTRUCTW(None, FO_DELETE, path + "\0", None,
                             FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI, False, None, None)
        result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        if result or op.fAnyOperationsAborted or os.path.exists(path):
            raise OSError(f"the Recycle Bin refused it (code {result})")
        return
    try:
        from send2trash import send2trash
    except ImportError:
        os.remove(path)
        return
    send2trash(path)


def _inside(path, folder) -> bool:
    n, f = _norm(path), _norm(folder).rstrip("\\/")
    return n == f or n.startswith(f + os.sep)


def find_images(folder, extensions: Sequence[str], exclude: Iterable = ()) -> List[Path]:
    """Every image file with one of the extensions in folder and its subfolders, sorted by path.

    exclude: files or folders (e.g. the reference phantom) left out, with everything inside them.
    Clarius exports: where a folder has *_rf.raw files, its other .raw files (_env.raw, _iq.raw) are left out;
    a capture extracted from a .tar next to it (<name>_extracted or <name> folder) is left out: the .tar is the
    image (so the list does not change once the scan loader has extracted it)."""
    folder = Path(folder)
    exts = tuple(e.lower() for e in extensions)
    excluded = [p for p in exclude if p]

    def is_excluded(p: Path) -> bool:
        return any(_inside(p, e) for e in excluded)

    found = []
    for root, dirs, files in os.walk(folder):
        dirs.sort()
        root_p = Path(root)
        if is_excluded(root_p):
            dirs[:] = []
            continue
        names = [f for f in sorted(files) if f.lower().endswith(exts)]
        if any(f.lower().endswith("_rf.raw") for f in names):
            names = [f for f in names if not f.lower().endswith(".raw") or f.lower().endswith("_rf.raw")]
        found.extend(root_p / f for f in names if not is_excluded(root_p / f))

    tars = [f for f in found if f.suffix.lower() == ".tar"]
    twins = [t.parent / t.name[: -len(t.suffix)] for t in tars] + \
            [t.parent / f"{t.name[: -len(t.suffix)]}_extracted" for t in tars]
    found = [f for f in found if f.suffix.lower() == ".tar" or not any(_inside(f, d) for d in twins)]
    return sorted(found, key=natural_key)


def natural_key(p) -> list:
    """Sort key: numbers in the path as numbers (capture_2 before capture_10), case ignored."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(p).lower())]


@dataclass
class StackEntry:
    path: Path
    status: str = PENDING
    roi_file: str = ""
    roi_method: str = ""
    note: str = ""
    updated: str = ""
    reference: List[str] = field(default_factory=list)   # reference capture(s) for this image ([]: none yet)
    reference_by: str = ""                                # BY_MATCH / BY_USER / BY_FIXED
    reference_label: str = ""                             # shown on the bar
    reference_problem: str = ""                           # why no reference matched (closest differences)


class ImageStack:
    """The images of one stack folder, the one shown, their references and the CSV log."""

    def __init__(self, folder, images: Sequence, phantom_path, scan_loader_kwargs: Optional[dict] = None,
                 library=None):
        self.folder = Path(folder)
        self.entries: List[StackEntry] = [StackEntry(Path(p)) for p in images]
        self.phantom_path = phantom_path              # the reference box: files, or reference folder(s)
        self.scan_loader_kwargs = dict(scan_loader_kwargs or {})
        self.library = library                        # ReferenceLibrary (a reference per image) or None
        self.seg_type: Optional[str] = None          # ROI method chosen on the first image, used for the next ones
        self.delete_replaced_rois = False             # an image's new ROI sends its earlier ROI file to the bin
        self.index = 0
        self._read_log()
        if library is None:
            fixed = phantom_path if isinstance(phantom_path, (list, tuple)) else [phantom_path]
            for e in self.entries:
                e.reference, e.reference_by = [str(p) for p in fixed], BY_FIXED
                e.reference_label = "; ".join(Path(p).name for p in fixed)
        self.index = self.first_unfinished() if self.first_unfinished() is not None else 0

    # ------------------------------------------------------------------ building
    @classmethod
    def from_folder(cls, folder, extensions: Sequence[str], phantom_path, scan_loader_kwargs=None,
                    match_references: bool = False,
                    progress: Optional[Callable[[str, int, int], None]] = None) -> "ImageStack":
        """match_references (Clarius): phantom_path files / folders are a reference library and every image gets
        its matching reference set. Raises ValueError when references and images cannot be told apart."""
        phantoms = [str(p) for p in (phantom_path if isinstance(phantom_path, (list, tuple)) else [phantom_path])]
        if not match_references:
            return cls(folder, find_images(folder, extensions, exclude=phantoms), phantom_path, scan_loader_kwargs)

        from .reference_match import ReferenceLibrary, is_reference_named
        ref_captures: List[Path] = []
        for p in phantoms:
            if not os.path.isdir(p):
                ref_captures.append(Path(p))
            elif _inside(folder, p) or _inside(p, folder):   # references and images in the same folder tree
                root = p if _inside(folder, p) else folder
                named = [c for c in find_images(p, extensions) if is_reference_named(c, root)]
                if not named:
                    raise ValueError(
                        f"The reference folder {Path(p).name} holds the images too, and no folder in it is named "
                        "like a reference (e.g. Reference, Ref, Phantom), so references and images cannot be told "
                        "apart. Choose a folder with only reference captures, or the reference files.")
                ref_captures.extend(named)
            else:
                ref_captures.extend(find_images(p, extensions))
        if not ref_captures:
            raise ValueError("No reference captures found in the reference folder(s).")
        images = find_images(folder, extensions, exclude=[str(c) for c in ref_captures])
        library = ReferenceLibrary(ref_captures,
                                   progress=(lambda i, n: progress("Reading reference settings", i, n))
                                   if progress else None)
        stack = cls(folder, images, phantom_path, scan_loader_kwargs, library=library)
        stack.match_all(progress=(lambda i, n: progress("Matching images to references", i, n))
                        if progress else None)
        return stack

    def match_all(self, progress: Optional[Callable[[int, int], None]] = None) -> None:
        """The matching reference set of every image (a reference chosen by hand earlier, in the log, is kept)."""
        for i, e in enumerate(self.entries):
            if progress:
                progress(i, len(self.entries))
            if e.reference_by == BY_USER and e.reference and all(os.path.exists(r) for r in e.reference):
                e.reference_label = self._label_of(e.reference)
                continue
            self._match_entry(e)

    def hand_chosen(self) -> List[int]:
        """Images (not skipped) whose reference was chosen by hand on an earlier pass (read from the log)."""
        return [i for i, e in enumerate(self.entries) if e.reference_by == BY_USER and e.status != SKIPPED]

    def forget_hand_choices(self, indices: Iterable[int]) -> None:
        """Choose these images' references again: match them as on a first pass (a matching set, or none: the
        reference is asked for when the image is reached). The log changes when a reference is chosen."""
        for i in indices:
            e = self.entries[i]
            if e.reference_by == BY_USER:
                if e.note.startswith("reference chosen by hand"):
                    e.note = ""
                self._match_entry(e)

    def _match_entry(self, e: "StackEntry") -> None:
        from .reference_match import capture_settings
        e.reference, e.reference_by, e.reference_label, e.reference_problem = [], "", "", ""
        try:
            settings = capture_settings(e.path)
        except Exception as ex:
            e.reference_problem = f"could not read the image's settings (rf.yml): {ex}"
            return
        best = self.library.best_for(e.path, settings)
        if best is not None:
            e.reference, e.reference_by = [str(c) for c in best.captures], BY_MATCH
            e.reference_label = best.label(self.folder)
        else:
            closest = self.library.ranked(settings)[:1]
            e.reference_problem = ("no reference matches; closest " + closest[0].label(self.folder) + " differs in: "
                                   + "; ".join(closest[0].differences)) if closest else "no reference captures"

    def _label_of(self, captures: Sequence[str]) -> str:
        folders = {str(Path(c).parent) for c in captures}
        name = Path(os.path.commonpath(list(folders))) if folders else Path()
        try:
            name = name.resolve().relative_to(self.folder.resolve())
        except ValueError:
            pass
        return f"{name} ({len(captures)} capture{'s' if len(captures) != 1 else ''})"

    # ------------------------------------------------------------------ references
    def needs_reference(self, index: Optional[int] = None) -> bool:
        return not self.entries[self.index if index is None else index].reference

    def set_reference(self, captures: Sequence, index: Optional[int] = None, note: str = "") -> None:
        """A reference chosen by hand for an image (kept in the log, also when the pass is resumed)."""
        e = self.entries[self.index if index is None else index]
        e.reference, e.reference_by = [str(c) for c in captures], BY_USER
        e.reference_label = self._label_of(e.reference)
        if note:
            e.note = note
        self.write_log()

    def reference_for(self, index: Optional[int] = None):
        """The phantom path(s) to load with the image (one path or a list, as the scan loader takes them)."""
        ref = self.entries[self.index if index is None else index].reference
        return ref[0] if len(ref) == 1 else list(ref)

    # ------------------------------------------------------------------ log
    @property
    def log_path(self) -> Path:
        return self.folder / STACK_LOG_NAME

    def _key(self, path) -> str:
        try:
            return str(Path(path).resolve().relative_to(self.folder.resolve()))
        except ValueError:
            return str(Path(path).resolve())

    def _path_of(self, key: str) -> str:
        p = Path(key)
        return str(p if p.is_absolute() else self.folder / p)

    def _read_log(self) -> None:
        """Status (and a reference chosen by hand) of every image from an earlier pass."""
        if not self.log_path.exists():
            return
        try:
            with open(self.log_path, newline="", encoding="utf-8") as f:
                rows = {os.path.normcase(r.get("image", "")): r for r in csv.DictReader(f)}
        except (OSError, csv.Error):
            return
        for e in self.entries:
            r = rows.get(os.path.normcase(self._key(e.path)))
            if r and r.get("status") in STATUSES:
                e.status = r["status"]
                e.roi_file, e.roi_method = r.get("roi_file") or "", r.get("roi_method") or ""
                e.note, e.updated = r.get("note") or "", r.get("updated") or ""
                if (r.get("reference_by") or "") == BY_USER and r.get("reference"):
                    e.reference = [self._path_of(k) for k in r["reference"].split(";") if k.strip()]
                    e.reference_by = BY_USER

    def write_log(self) -> None:
        with open(self.log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            w.writeheader()
            for e in self.entries:
                w.writerow({"image": self._key(e.path), "status": e.status, "roi_file": e.roi_file,
                            "roi_method": e.roi_method, "reference": ";".join(self._key(r) for r in e.reference),
                            "reference_by": e.reference_by, "note": e.note or e.reference_problem,
                            "updated": e.updated})

    # ------------------------------------------------------------------ state
    def __len__(self) -> int:
        return len(self.entries)

    @property
    def current(self) -> StackEntry:
        return self.entries[self.index]

    def counts(self) -> dict:
        c = {s: sum(e.status == s for e in self.entries) for s in STATUSES}
        c["no reference"] = sum(e.status == PENDING and not e.reference for e in self.entries)
        return c

    def first_unfinished(self, start: int = 0) -> Optional[int]:
        """The first pending image from start on, wrapping round to the beginning; None when all are finished."""
        n = len(self.entries)
        for k in range(n):
            i = (start + k) % n
            if self.entries[i].status == PENDING:
                return i
        return None

    def _set(self, index: int, status: str, roi_file: str = "", roi_method: str = "", note: str = "") -> None:
        e = self.entries[index]
        e.status, e.roi_file, e.roi_method, e.note = status, roi_file, roi_method, note
        e.updated = datetime.now().isoformat(timespec="seconds")
        self.write_log()

    def mark_done(self, roi_file: str, roi_method: str = "", index: Optional[int] = None) -> List[str]:
        """Log the image's ROI. With delete_replaced_rois on, the image's earlier ROI file (if QuantUS wrote it and
        no other image uses it) goes to the Recycle Bin; returns the files removed."""
        i = self.index if index is None else index
        e = self.entries[i]       # the note of a reference chosen by hand stays (an earlier skip's does not)
        old = e.roi_file
        self._set(i, DONE, roi_file=str(roi_file), roi_method=roi_method,
                  note=e.note if e.reference_by == BY_USER else "")
        if not (self.delete_replaced_rois and old) or _norm(old) == _norm(roi_file):
            return []
        if any(_norm(o.roi_file) == _norm(old) for k, o in enumerate(self.entries) if k != i and o.roi_file):
            return []
        return discard_roi_file(old)

    def mark_skipped(self, note: str = "", index: Optional[int] = None) -> None:
        i = self.index if index is None else index
        e = self.entries[i]
        # a skipped image keeps the ROI file of an earlier pass in the log (not deleted)
        self._set(i, SKIPPED, roi_file=e.roi_file, roi_method=e.roi_method, note=note)

    def reopen(self, indices: Iterable[int]) -> None:
        """Images to draw again (e.g. the skipped ones, or every image): back to pending. Their ROI file stays in the
        log, so the ROI page shows the earlier ROI to keep or change (going on to another image saves it again).
        The stack then starts at the first of them."""
        stamp = datetime.now().isoformat(timespec="seconds")
        for i in indices:
            e = self.entries[i]
            e.status, e.updated = PENDING, stamp
            if e.reference_by != BY_USER:          # a skip's reason goes; a reference chosen by hand stays
                e.note = ""
        self.write_log()
        first = self.first_unfinished()
        self.index = first if first is not None else 0

    def next_index(self) -> Optional[int]:
        """The image to go to after the current one: the next pending one (wrapping round), else None."""
        return self.first_unfinished(self.index + 1)
