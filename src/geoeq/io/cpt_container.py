"""
CPT data container -- holds depth, qc, fs, u2 arrays plus methods to
apply normalization and classification.

This is a thin wrapper that composes the functional API from
``ge.site.cpt`` so users can write::

    cpt = CPT.from_gef("file.gef")
    cpt.normalize(sigma_v_profile)
    cpt.classify()
    cpt.plot_sbt()
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np


class CPT:
    """Container for a single CPT sounding.

    Attributes
    ----------
    depth : ndarray
        Depth (m).
    qc : ndarray
        Cone tip resistance (kPa), as the ``cpt_*`` functions need it.
    fs : ndarray
        Sleeve friction (kPa). Zeros if not given; NaN if a file has none.
    u2 : ndarray
        Pore pressure behind cone (kPa). Default zeros.
    title : str
        Sounding name.
    """

    def __init__(
        self,
        depth: Sequence[float],
        qc: Sequence[float],
        fs: Sequence[float] = None,
        u2: Sequence[float] = None,
        title: str = "CPT",
    ):
        self.depth = np.asarray(depth, dtype=float)
        self.qc = np.asarray(qc, dtype=float)
        self.fs = (np.asarray(fs, dtype=float)
                   if fs is not None else np.zeros_like(self.depth))
        self.u2 = (np.asarray(u2, dtype=float)
                   if u2 is not None else np.zeros_like(self.depth))
        self.title = title
        self._normalized = None

    @classmethod
    def from_gef(cls, path: Union[str, Path]) -> "CPT":
        """Build a CPT from a GEF file, with stresses in kPa.

        The columns are found by their GEF quantity number: 2 = qc,
        3 = fs, 6 = u2, and 11 (corrected depth) or else 1 (penetration
        length) for the depth. They are converted from the file's units.
        """
        from geoeq.io.gef_reader import read_gef
        gef = read_gef(path)
        found = {}
        for info in gef["column_info"]:
            found.setdefault(info["quantity"], info)

        def col(quantity, what, to_unit):
            info = found.get(str(quantity))
            if info is None:
                return None
            return gef["data"][info["name"]] * to_unit(info["unit"], what)

        depth = col(11, "depth", _to_m)
        if depth is None or np.all(np.isnan(depth)):
            depth = col(1, "depth", _to_m)
        qc = col(2, "qc", _to_kpa)
        if depth is None or qc is None:
            raise ValueError(
                "The GEF file has no column with quantity number 1 or 11 "
                "(depth) or 2 (qc). Read it with read_gef and build the CPT "
                "yourself, in kPa.")
        fs = col(3, "fs", _to_kpa)
        return cls(depth=depth, qc=qc,
                   fs=np.full_like(depth, np.nan) if fs is None else fs,
                   u2=col(6, "u2", _to_kpa), title=Path(path).stem)

    @classmethod
    def from_ags(cls, path: Union[str, Path], loca_id: str = None,
                 test: str = None) -> "CPT":
        """Build a CPT from an AGS4 file, with stresses in kPa.

        Uses the SCPT group (or STCN / CPTU / CPTC): depth ``_DPTH``, qc
        ``_RES``, fs ``_FRES`` and u2 ``_PWP2``, converted from the units
        in the file.

        Parameters
        ----------
        path : str or Path
            AGS file path.
        loca_id, test : str, optional
            ``LOCA_ID`` and ``SCPG_TESN`` of the sounding. Needed when the
            file holds more than one.
        """
        from geoeq.io.ags_reader import read_ags
        ags = read_ags(path)
        name = next((g for g in ("SCPT", "STCN", "CPTU", "CPTC")
                     if g in ags), None)
        if name is None:
            raise ValueError("No CPT-like group (SCPT/STCN/CPTU) in AGS file.")
        group = ags[name]

        def key(row):
            return row.get("LOCA_ID", ""), row.get("SCPG_TESN", "")

        everything = list(dict.fromkeys(key(r) for r in group["data"]))
        chosen = [k for k in everything
                  if loca_id in (None, k[0]) and test in (None, k[1])]
        if len(chosen) != 1:
            raise ValueError(
                f"{len(chosen)} soundings match. Set loca_id and test to one "
                f"of these (LOCA_ID, SCPG_TESN): {everything}")
        rows = [r for r in group["data"] if key(r) == chosen[0]]
        units = dict(zip(group["headings"], group["units"]))

        def col(suffixes, what, to_unit):
            for suffix in suffixes:
                heading = f"{name}_{suffix}"
                if heading in group["headings"]:
                    values = [_number(r.get(heading)) for r in rows]
                    if not np.all(np.isnan(values)):
                        unit = units.get(heading, "")
                        return np.array(values) * to_unit(unit, what)
            return None

        depth = col(("DPTH",), "depth", _to_m)
        qc = col(("RES", "QC"), "qc", _to_kpa)
        if depth is None or qc is None:
            raise ValueError(
                f"{name}_DPTH or {name}_RES is missing or empty in the file.")
        fs = col(("FRES", "FS"), "fs", _to_kpa)
        return cls(depth=depth, qc=qc,
                   fs=np.full_like(depth, np.nan) if fs is None else fs,
                   u2=col(("PWP2", "U2"), "u2", _to_kpa),
                   title=(Path(path).stem if len(everything) == 1
                          else " ".join(t for t in chosen[0] if t)))

    def __len__(self) -> int:
        return len(self.depth)

    def __repr__(self) -> str:
        return (f"CPT({self.title!r}, n={len(self)}, "
                f"z={self.depth.min():.1f}..{self.depth.max():.1f} m)")


_KPA = {
    "pa": 1e-3, "kpa": 1.0, "mpa": 1000.0, "kn/m2": 1.0, "mn/m2": 1000.0,
    "n/mm2": 1000.0, "bar": 100.0,
}
_M = {"m": 1.0, "cm": 0.01, "mm": 0.001}


def _factor(table: dict, unit: str, what: str) -> float:
    plain = unit.strip().lower().replace("^", "").replace("\u00b2", "2")
    if plain not in table:
        raise ValueError(f"Unknown unit '{unit}' for {what}.")
    return table[plain]


def _to_kpa(unit: str, what: str) -> float:
    return _factor(_KPA, unit, what)


def _to_m(unit: str, what: str) -> float:
    return _factor(_M, unit, what)


def _number(text) -> float:
    """A field of an AGS file; an empty one is NaN."""
    if text is None or not text.strip():
        return np.nan
    return float(text)
