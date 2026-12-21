# OpenFOAM Foundation 10 Core File & Naming Conventions
tags: general, pisoFoam, pimpleFoam, buoyantFoam, interFoam, reactingFoam, rhoCentralFoam, rhoSimpleFoam, shallowWaterFoam

- Single-phase material properties live in `constant/physicalProperties` (OpenFOAM 10 replaced legacy `transportProperties` and `thermophysicalProperties`).
- Turbulence/viscosity-regime selection lives in `constant/momentumTransport` (OpenFOAM 10 replaced legacy `turbulenceProperties`).
- Thermal diffusion turbulence models live in `constant/thermophysicalTransport` (`RAS { model unityLewisEddyDiffusivity; Prt 0.85; }` or `laminar { model Fourier; }`).
- Seven-dimensional SI header vector order is `[kg m s K mol A cd]`:
  - Velocity `U`: `[0 1 -1 0 0 0 0]`
  - Kinematic pressure `p` (`pisoFoam`, `pimpleFoam`): `[0 2 -2 0 0 0 0]`
  - Dynamic pressure `p`, `p_rgh` (`buoyantFoam`, `interFoam`, `reactingFoam`, `rhoCentralFoam`, `rhoSimpleFoam`): `[1 -1 -2 0 0 0 0]`
  - Kinematic viscosity `nu`, `nut`, `nuTilda`: `[0 2 -1 0 0 0 0]`
  - Temperature `T`: `[0 0 0 1 0 0 0]`, Density `rho`: `[1 -3 0 0 0 0]`
  - TKE `k`: `[0 2 -2 0 0 0 0]`, `epsilon`: `[0 2 -3 0 0 0 0]`, `omega`: `[0 0 -1 0 0 0 0]`
  - Dimensionless (`alpha.*`, species mass fractions): `[0 0 0 0 0 0 0]`
- In `system/fvSchemes`, always specify explicit gradient operator names when using `LUST` or `linearUpwind`, e.g. `Gauss linearUpwind grad(U);` or `Gauss LUST grad(U);`.
- In `system/fvSolution`, transient PISO/PIMPLE solvers require both `p` and `pFinal` (or `p_rgh` and `p_rghFinal`) subdictionaries inside `solvers {}` (with `relTol 0;` in `*Final`).
- Avoid `#include`, `#codeStream`, `#calc`, and `format binary`. Use plain ASCII `FoamFile` headers.
