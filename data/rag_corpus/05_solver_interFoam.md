# interFoam Solver Reference (OF10)
tags: interFoam, multiphase, vof, transient

- Incompressible two-phase VOF solver using MULES interface compression.
- OF10 `constant/` layout:
  - `phaseProperties`: `phases (water air); sigma <val>;` (or `(fuel air)`)
  - `physicalProperties.<phase1>` & `physicalProperties.<phase2>`: `viscosityModel constant; nu [0 2 -1 0 0 0 0] <nu>; rho [1 -3 0 0 0 0 0] <rho>;`
  - `g`: `dimensions [0 1 -2 0 0 0 0]; value (0 0 -9.81);` (or `(0 0 0)` if gravity neglected)
  - `momentumTransport`
- Required `0/` fields: `U`, `p_rgh` `[1 -1 -2 0 0 0 0]`, `alpha.<phase1>` `[0 0 0 0 0 0 0]`.
- `fvSolution` MUST include `"alpha.<phase1>.*" { nAlphaCorr 2; nAlphaSubCycles 1; cAlpha 1; MULESCorr yes; nLimiterIter 5; solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0; }`, plus `pcorr`, `pcorrFinal`, `p_rgh`, `p_rghFinal`, `U`, `UFinal` (and `"(k|epsilon|omega|nuTilda)"` plus `"(k|epsilon|omega|nuTilda)Final"` when a turbulence model is active).
- `fvSchemes` includes `div(rhoPhi,U)`, `div(phi,alpha)`, `div(phirb,alpha) Gauss linear;`, `div(((rho*nuEff)*dev2(T(grad(U)))))`.
- `setFieldsDict` initializes rectangular regions with `boxToCell { box (x0 y0 z0) (x1 y1 z1); fieldValues ( volScalarFieldValue alpha.<phase1> 1 ); }`.
