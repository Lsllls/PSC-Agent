# pimpleFoam Solver Reference (OF10)
tags: pimpleFoam, incompressible, transient, CrossPowerLaw, generalisedNewtonian

- Transient incompressible PIMPLE solver in OpenFOAM Foundation 10.
- `constant/physicalProperties` ONLY accepts `viscosityModel constant;` (or `Newtonian;`) with `nu <nu0>;` (zero-strain kinematic viscosity `[0 2 -1 0 0 0 0]`). Do NOT put `viscosityModel CrossPowerLaw;` in `constant/physicalProperties`!
- Non-Newtonian `CrossPowerLaw` (and other strain-rate models) MUST be configured in **`constant/momentumTransport`** using British spelling **`generalisedNewtonian`**:
  ```
  simulationType laminar;
  laminar
  {
      model           generalisedNewtonian;
      viscosityModel  CrossPowerLaw;
      nuInf           <nuInf>;
      m               <m>;
      n               <n>;
  }
  ```
  (The zero-shear viscosity `nu0` comes from `nu <nu0>;` inside `constant/physicalProperties`.)
- `system/fvSolution` requires `PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }` plus `p`, `pFinal`, `U`, `UFinal` solvers. For elevated Courant numbers (`maxCo > 1`), use PIMPLE outer correctors (`nOuterCorrectors 5;` with `momentumPredictor yes;`, `relaxationFactors { fields { "p.*" 0.3; } equations { "(U|k|epsilon|omega|nuTilda)" 0.7; "(U|k|epsilon|omega|nuTilda)Final" 1; } }`) and bounded first-order `Gauss upwind` (or `Gauss limitedLinearV 1`) convection to prevent adaptive `deltaT` collapse.
- Supports `adjustTimeStep yes; maxCo <val>;` with `writeControl adjustableRunTime;`.
- Open channel outlet: `p` `fixedValue; value uniform 0;`, `U` `zeroGradient;` (or `inletOutlet`).
