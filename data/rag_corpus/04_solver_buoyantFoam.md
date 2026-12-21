# buoyantFoam Solver Reference (OF10)
tags: buoyantFoam, buoyancy, thermal, transient

- Unified buoyant flow solver in OpenFOAM 10 (replaces legacy `buoyantPimpleFoam`/`buoyantSimpleFoam`).
- Boussinesq `constant/physicalProperties`:
  `thermoType { type heRhoThermo; mixture pureMixture; transport const; thermo hConst; equationOfState Boussinesq; specie specie; energy sensibleEnthalpy; }`
  `mixture { specie { molWeight 28.9; } equationOfState { rho0 1; T0 300; beta 3e-3; } thermodynamics { Cp 1000; Hf 0; } transport { mu 1e-3; Pr 0.7; } }`
- Requires `constant/g` (`dimensions [0 1 -2 0 0 0 0]; value (0 -9.81 0);`), `constant/momentumTransport`, `constant/thermophysicalTransport` (set `simulationType laminar;` for laminar natural convection).
- If `rho` output is requested, register a `writeObjects` functionObject (`libs ("libutilityFunctionObjects.so"); objects (rho); writeControl writeTime;`) in `system/controlDict`.
- Required `0/` fields: `U`, `T`, `p` `[1 -1 -2 0 0 0 0]`, `p_rgh` `[1 -1 -2 0 0 0 0]`, `alphat` `[1 -1 -1 0 0 0 0]`.
- Walls for `p_rgh`: `fixedFluxPressure; value uniform 1e5;`. Closed cavity sets `pRefCell 0; pRefValue 1e5;` in `PIMPLE`.
- `divSchemes` must include `div(phi,U)`, `div(phi,h)`, `div(phi,K)`, `div(((rho*nuEff)*dev2(T(grad(U)))))`.
