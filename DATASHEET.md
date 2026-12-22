# TCAD-Bench v1.1 datasheet

DEVSIM drift-diffusion simulations cover silicon, germanium, GaAs, GaN, 4H-SiC, MoS₂ and WS₂. The dataset includes 1D, 2D and 3D p-n junctions, 1D Schottky channels and a transient family. Of 100,000 attempts, 98,037 sweeps completed, 1,676 stopped early and 287 were unusable. The last converged step of a partial sweep can differ from the requested endpoint.

The schema 3.1 file stores potential in volts and electron and hole densities as base-10 logarithms. Use node_offsets, field_offsets and step_offsets to recover variable mesh and sweep sizes. The meta dataset contains device parameters. Simulation agreement does not establish physical accuracy on fabricated devices. No experimental measurements are included.

## Study protocol in v1.1

Use `tcad_bench_v1.1.h5` (schema 3.1). Rows index 99,713 retained simulations. The study includes 78,945 bias sweeps with at most 3,000 nodes. The training pool contains 47,132 devices. Calibration reserves 5,236 additional devices. The training pool and calibration pool exclude the union of the four test masks.

| HDF5 dataset | Interpretation |
|---|---|
| `splits/<name>` | Authoritative Boolean membership over all HDF5 rows |
| `paper/training_pairs` | 60,000 ordered pairs of device row and bias step covering 35,004 distinct devices |
| `paper/calibration` | 1,000 ordered calibration rows |
| `paper/test_interp` | 500 random cases drawn from the non-MoS₂, in-range subset |
| `paper/test_geom` | 500 devices longer than the empirical 85th percentile |
| `paper/test_mat` | 500 held-out MoS₂ devices |
| `paper/test_hard` | 500 devices strictly above the within-family 90th percentile of solver effort |
| `split` | Convenience label with material, geometry, solver effort and random priority in that order |
| `split_all_records` | Historical v1.0 labels, for provenance only |

All indices start at zero. Use the last converged bias for calibration and testing, including partial sweeps. Ties exclude some devices from the upper quantiles. The 2,000 test rows cover 1,986 distinct devices. Retain the original order and membership for each slice. Using the convenience label alone loses overlapping cases. Solver effort is a retrospective selection variable derived from solver runs. Exclude it from predictor inputs.

