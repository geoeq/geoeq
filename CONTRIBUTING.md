# Contributing to GeoEq

Corrections are the most useful contribution. If a function gives a wrong
number, open an issue with the function, your input, the value you expected
and its source. Pull requests are welcome too; for a new feature, please open
an issue first so we can agree on it.

## Set up

```bash
git clone https://github.com/geoeq/geoeq.git
cd geoeq
pip install -e ".[dev]"
pytest
```

`pytest` runs the tests and the examples in the docstrings.

## Rules for formulas

1. **Cite the source**: book or paper, edition, and the equation or table.
2. **Test it independently.** Compare with a published example, a hand
   calculation, equilibrium or a numerical integration. A test that repeats
   the formula of the code proves nothing.
3. **Use every input or refuse it.** An argument that has no effect must raise
   `ValueError`, not be ignored.
4. **Give the limits.** Outside the range of the source, raise an error or
   warn.

## Units

Functions in `geoeq` take SI units: m, kN, kPa, kN/m³. State the unit of each
argument in the docstring.

A new function also needs an entry in `src/geoeq/us.py`: in `_WRAPPED` if any
input or result has a unit, in `_SAME` if none has, or in `_SI_ONLY` if it has
no US version. A test fails until it is there.

## With each change

- Update the docstring, `CHANGELOG.md` and, if it describes the function,
  `docs/GeoEq-Handbook.tex`.
- If a result changes, list the function in the changelog so that users can
  recheck earlier calculations.
