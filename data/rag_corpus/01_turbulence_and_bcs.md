# OpenFOAM 10 Turbulence Models and Wall Functions
tags: general, pisoFoam, pimpleFoam, reactingFoam, rhoCentralFoam, rhoSimpleFoam, interFoam

- `constant/momentumTransport` examples:
  - Laminar: `simulationType laminar;`
  - RAS k-epsilon: `simulationType RAS; RAS { model kEpsilon; turbulence on; printCoeffs on; }`
    Requires `0/k`, `0/epsilon`, `0/nut`. Wall patches use `kqRWallFunction`, `epsilonWallFunction`, `nutkWallFunction`.
  - RAS k-omega SST: `simulationType RAS; RAS { model kOmegaSST; turbulence on; printCoeffs on; }`
    Requires `0/k`, `0/omega`, `0/nut` AND `wallDist { method meshWave; }` in `system/fvSchemes`. Wall patches use `kqRWallFunction`, `omegaWallFunction`, `nutkWallFunction`.
  - RAS Spalart-Allmaras: `simulationType RAS; RAS { model SpalartAllmaras; turbulence on; printCoeffs on; }`
    Requires `0/nuTilda`, `0/nut` AND `wallDist { method meshWave; }` in `system/fvSchemes`. Wall patches use `fixedValue; value uniform 0;` (or `zeroGradient`) for `nuTilda`, `nutUSpaldingWallFunction` or `nutkWallFunction` for `nut`. **Important**: Spalart-Allmaras computes `chi = nuTilda / nu`, so molecular viscosity `mu`/`nu` MUST be strictly positive (even in near-inviscid compressible cases use a tiny positive value such as `mu 1e-12;`, never exact `mu 0;`, to avoid `SIGFPE` divide-by-zero).
  - Compressible RAS/LES (`buoyantFoam`, `reactingFoam`, `rhoCentralFoam`, `rhoSimpleFoam`): ALWAYS include `0/alphat` (`dimensions [1 -1 -1 0 0 0 0];`, walls use `type compressible::alphatWallFunction; Prt 0.85; value uniform 0;`, inlets/outlets use `calculated; value uniform 0;`).
  - LES Smagorinsky: `simulationType LES; LES { model Smagorinsky; turbulence on; printCoeffs on; delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 1; } }` (requires `0/nut`).
  - LES dynamicKEqn: `simulationType LES; LES { model dynamicKEqn; turbulence on; printCoeffs on; delta cubeRootVol; cubeRootVolCoeffs { deltaCoeff 1; } }` (requires `0/k`, `0/nut`).
- Geometric constraint patches (`empty`, `symmetryPlane`, `symmetry`, `wedge`) in `blockMeshDict` / `polyMesh/boundary` (including auto-generated `defaultFaces` in 2D cases) MUST use the **exact same type** in EVERY `0/*` field's `boundaryField` (never `zeroGradient`, `slip`, or `noSlip`).
- Axisymmetric cases use paired `wedge` patches of small angle (~5 deg).
