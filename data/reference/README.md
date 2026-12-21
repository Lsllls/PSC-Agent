# Independent Numerical Reference Metadata (FoamBench-126)

Each subdirectory under `data/reference/<case_name>/` contains `reference.json`, which records the solver name, terminal physical time, OpenFOAM execution commands, and cryptographic SHA-256 digests (`archive_sha256` and per-field `member_sha256`) for the 126 independent OpenFOAM Foundation 10 reference solutions used for post-hoc field-fidelity cross-checks.

The 1.64 GB binary field tarballs (`reference.tar.gz`, including 10 `damBreakWithObstacle` cases exceeding GitHub's 100 MB single-file limit) are omitted from this Git repository. All case-level quantitative fidelity metrics (`L2`, `NMSE`, `NMSE_gauge`) computed against these references are archived directly in `results/exp2_foambench126/*/logs/field_fidelity.jsonl` and `figures/appendix_manifest.json`.
