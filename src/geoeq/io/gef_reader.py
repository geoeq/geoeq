"""
GEF-CPT reader (Dutch geotechnical exchange format).

A GEF file has a header section of ``#KEY= value`` lines, ending with
``#EOH=``, followed by columnar data. For CPT files the relevant header
keys are:

* ``#COLUMN`` -- number of data columns
* ``#COLUMNINFO=  index, unit, name, quantity`` -- one per column
* ``#COLUMNSEPARATOR`` -- field separator
* ``#COLUMNVOID=  index, value`` -- placeholder for "no reading", per column
* ``#RECORDSEPARATOR`` -- end of a row (default a new line, often ``!``)

Reference: NEN 5104 / GEF-CPT-Report -- https://publicwiki.deltares.nl/
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np


def read_gef(path, encoding: str = "latin-1") -> Dict:
    """Read a Dutch GEF-CPT file.

    Parameters
    ----------
    path : str or Path
        Path to the .gef file.
    encoding : str
        File encoding (most GEF files are 'latin-1'). Default.

    Returns
    -------
    dict
        ``{'header': {...}, 'columns': [...], 'units': [...],
        'data': {colname: ndarray, ...}, 'column_info': [...]}``. The values
        are as in the file, in the file's units, with voids as NaN. A name
        that occurs twice gets ``_2`` added.

    Raises
    ------
    ValueError
        If a data row cannot be read, rather than leaving it out.

    Reference
    ---------
    NEN -- GEF file specification (CPT-Report).
    """
    path = Path(path)
    lines = path.read_text(encoding=encoding, errors="replace").splitlines()

    header: Dict[str, str] = {}
    column_info: List[dict] = []
    sep, record_sep = None, None
    voids: List[tuple] = []
    body: List[str] = []

    for n, raw_line in enumerate(lines):
        line = raw_line.strip()
        if line.startswith("#EOH"):
            body = lines[n + 1:]
            break
        if not line.startswith("#") or "=" not in line:
            continue
        key, _, value = line[1:].partition("=")
        key, value = key.strip().upper(), value.strip()
        toks = [t.strip() for t in value.split(",")]
        if key == "COLUMNSEPARATOR":
            sep = value or None
        elif key == "RECORDSEPARATOR":
            record_sep = value or None
        elif key == "COLUMNINFO" and len(toks) >= 3:
            idx = int(toks[0]) if toks[0].isdigit() else len(column_info) + 1
            column_info.append({
                "index": idx, "unit": toks[1], "name": toks[2],
                "quantity": toks[3] if len(toks) > 3 else ""})
        elif key == "COLUMNVOID" and len(toks) >= 2:
            try:
                voids.append((int(toks[0]), float(toks[1])))
            except ValueError:
                raise ValueError(
                    f"{path.name}: cannot read '{line}'.") from None
        else:
            header[key] = value

    text = "\n".join(body)
    if record_sep:
        text = text.replace(record_sep, "\n")

    column_info.sort(key=lambda c: c["index"])
    n_cols = max((c["index"] for c in column_info), default=0)
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        if sep is None:
            parts = line.split()
        else:
            parts = [p.strip() for p in line.split(sep)]
            while parts and not parts[-1]:
                parts.pop()
        try:
            vals = [float(p) if p else np.nan for p in parts]
        except ValueError:
            vals = []
        if not vals or len(vals) < n_cols:
            raise ValueError(
                f"{path.name}: cannot read the data row '{line.strip()}' "
                f"as {n_cols} numbers.")
        rows.append(vals[:n_cols])

    arr = np.array(rows, dtype=float).reshape(len(rows), n_cols)
    for idx, void in voids:
        if 1 <= idx <= n_cols:
            column = arr[:, idx - 1]
            column[np.isclose(column, void, rtol=1e-9, atol=1e-9)] = np.nan

    data: Dict[str, np.ndarray] = {}
    for c in column_info:
        name, k = c["name"], 2
        while c["name"] in data:
            c["name"] = f"{name}_{k}"
            k += 1
        data[c["name"]] = arr[:, c["index"] - 1]

    return {
        "header": header, "columns": [c["name"] for c in column_info],
        "units": [c["unit"] for c in column_info],
        "data": data, "column_info": column_info,
    }
