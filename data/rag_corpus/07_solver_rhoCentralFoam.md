# rhoCentralFoam Solver Reference (OF10)
tags: rhoCentralFoam, compressible, shock, transient

- Density-based explicit Kurganov-Tadmor central-upwind compressible flow solver.
- `constant/physicalProperties`: `hePsiThermo`, `pureMixture`, `const` transport (`mu`, `Pr`), `hConst` thermo (`Cp`, `Hf`), `perfectGas`, `specie` (`molWeight`). In OpenFOAM 10, `R_u = 8314.4626 J/(kmol·K)`, so specific gas constant is `R = 8314.4626 / molWeight`; **always ensure `Cv = Cp - R > 0`** (mismatching `Cp = 3.5` with `molWeight = 28.9` causes `Cv < 0` and fatal `Negative initial temperature`!). For non-dimensional supersonic setups (`T ~ 1 K`, `U ~ 1–20 m/s`, `gamma = 1.4`, `R = 1`), use `molWeight 8314.4626; Cp 3.5; Hf 0; mu 0; Pr 1;`. For dimensional air (`T >= 50 K`), use `molWeight 28.96; Cp 1005; Hf 0;`.
- Supersonic hyperbolic outlets MUST use `zeroGradient` extrapolation (never prescribe fixed static pressure on a supersonic outflow boundary).
- Required `0/` fields: `U` `[0 1 -1 0 0 0 0]`, `p` `[1 -1 -2 0 0 0 0]`, `T` `[0 0 0 1 0 0 0]` (`rho` is automatically written from EOS). If using RAS/LES turbulence (e.g. `SpalartAllmaras`, `kEpsilon`, `Smagorinsky`), ALSO include `0/alphat` (`compressible::alphatWallFunction` on walls) and `wallDist { method meshWave; }` (for `SpalartAllmaras`/`kOmegaSST`); for `SpalartAllmaras` specifically, keep `mu` strictly positive (e.g. `mu 1e-12;` instead of `0`) because `chi = nuTilda / nu` divides by zero when `mu = 0`.
- `system/fvSchemes`: set `fluxScheme Kurganov;`, `interpolationSchemes { default linear; reconstruct(rho) vanLeer; reconstruct(U) vanLeerV; reconstruct(T) vanLeer; }`, `divSchemes { default none; div(tauMC) Gauss linear; }`.
- `system/fvSolution`: `solvers { "(rho|rhoU|rhoE)" { solver diagonal; } "(U|e|h)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-10; relTol 0; } }`.
- Explicit CFL stability strictly requires small `maxCo` (typically 0.1–0.5).
