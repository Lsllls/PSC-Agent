# reactingFoam Solver Reference (OF10)
tags: reactingFoam, combustion, transient

- Compressible multi-species reacting flow solver in OpenFOAM Foundation 10.
- Uses `constant/physicalProperties` (`hePsiThermo`, `coefficientWilkeMultiComponentMixture`, `sutherland`, `janaf`, `sensibleEnthalpy`, `perfectGas`), plus `reactions`, `chemistryProperties`, `combustionProperties`, `momentumTransport`, `thermophysicalTransport`. In `constant/thermophysicalTransport`, multi-component laminar cases MUST use `laminar { model unityLewisFourier; }` (NOT single-component `Fourier`).
- **Important (no `#include` allowed)**: Because `#include` directives are disabled by the AST security boundary, copy `species ( ... );` and every species sub-dictionary (`specie`, `thermodynamics`, `transport`, `elements`) inline directly inside `constant/physicalProperties` from the read-only `constant/thermo.compressibleGas` asset preview (keep `inertSpecie N2;` and `defaultSpecie N2;` if applicable). Do NOT modify `constant/thermo.compressibleGas` itself.
- Required `0/` fields: `U`, `p` `[1 -1 -2 0 0 0 0]`, `T` `[0 0 0 1 0 0 0]`, `alphat` `[1 -1 -1 0 0 0 0]`, `Ydefault`, `Qdot` `[1 -1 -3 0 0 0 0]`, and every species field (e.g. `CH4`, `O2`, `N2`, `CO2`, `H2O`, all `[0 0 0 0 0 0 0]`).
- Ensure species mass fractions sum strictly to `1.0` at every inlet and in `internalField`!
- `divSchemes`: `div(phi,U)`, `div(phi,Yi_h)`, `div(phi,K)`, `div(phid,p)`, `div(((rho*nuEff)*dev2(T(grad(U)))))`.
- `fvSolution.solvers`: ALWAYS include explicit entries for **`rho`**, **`rhoFinal`**, **`p`**, **`pFinal`**, **`"(U|h|k|epsilon|nuTilda)"`**, **`"(U|h|k|epsilon|nuTilda)Final"`**, **`Yi`**, **`YiFinal`** (or `"Yi.*"` and `"rho.*"`), plus `PIMPLE {}`.
