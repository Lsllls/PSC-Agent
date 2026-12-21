# shallowWaterFoam Solver Reference (OF10)
tags: shallowWaterFoam, shallow_water, transient

- Transient depth-averaged inviscid shallow-water equations solver.
- `constant/gravitationalProperties`: MUST repeat the word token `g` for OpenFOAM 10 `dimensionedVector` syntax:
  `g g [0 1 -2 0 0 0 0] (0 0 -9.81); rotating false; mags [0 0 -1 0 0 0 0] 0;` (omitting the second `g` causes `expected word, found '['`).
- Required fields: `0/h` (fluid depth `[0 1 0 0 0 0 0]`), `0/hU` (discharge per unit width `[0 2 -1 0 0 0 0]`), `constant/h0` or `0/h0` (bed elevation `[0 1 0 0 0 0 0]`). `hTotal = h + h0`.
- `system/fvSchemes`: `divSchemes { default none; div(phiv,hU) Gauss limitedLinearV 1; }` (never omit `grad(...)` if using `LUST`!).
- `system/fvSolution`: MUST define a `PIMPLE { nOuterCorrectors 1; nCorrectors 2; }` sub-dictionary (NOT `PISO`) plus `h` and `hFinal` solvers.
- `system/setFieldsDict` initializes `h` and `h0` over bed elevation rectangles using `boxToCell`.
