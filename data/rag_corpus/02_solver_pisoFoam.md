# pisoFoam Solver Reference (OF10)
tags: pisoFoam, incompressible, transient

- Transient incompressible single-phase PISO solver.
- Required `constant/` files: `physicalProperties` (`viscosityModel constant; nu [0 2 -1 0 0 0 0] <val>;`), `momentumTransport`.
- Required `0/` fields: `U` `[0 1 -1 0 0 0 0]`, `p` `[0 2 -2 0 0 0 0]`, plus turbulence fields.
- Closed cavity/domain pressure reference inside `system/fvSolution`:
  `PISO { nCorrectors 2; nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue 0; }`
- `divSchemes`: `div(phi,U) Gauss limitedLinearV 1;`, `div((nuEff*dev2(T(grad(U))))) Gauss linear;`, plus turbulence `div(phi,k)`, `div(phi,epsilon)`, `div(phi,omega)`, `div(phi,nuTilda)`.
