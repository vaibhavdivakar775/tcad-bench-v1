# TCAD-Bench v1.1

Test whether a semiconductor surrogate predicts electrostatic potential accurately on unfamiliar materials and geometries. The [dataset](https://huggingface.co/datasets/Phoenix7757/tcad-bench-v1) contains 99,713 simulated devices. See [the datasheet](DATASHEET.md) for inclusion criteria and limitations.

## Quick start

Use Python 3.11 or later. Download tcad_bench_v1.1.h5 into this directory to run the two data checks. The score table runs without the large file.

```sh
python -m pip install numpy h5py
python score_table.py
python load_v11.py tcad_bench_v1.1.h5
python tests/test_release_rows.py tcad_bench_v1.1.h5 study_rows_v1.1.json
```

Read the last converged potential at one held-out device.

```python
import h5py
from load_v11 import potential
with h5py.File("tcad_bench_v1.1.h5", "r") as h:
    i = int(h["paper/test_mat"][0])
    print(potential(h, i)[:, -1])
```

## Score interpretation

The saved scores come from one five-member ensemble. Each method uses the 901st smallest error-to-score ratio from 1,000 calibration devices to scale its predicted bound. Coverage counts the fraction of true relative potential errors within the bound. The last column gives mean 90th-percentile quantile loss. Smaller is better. The projected score applies an electron contact correction to Schottky devices. None of the scores guarantees 90% coverage under shift.

This package reproduces statistics from saved predictions. It does not train the original models or regenerate the simulations. The parameter specification is in spec.py.

## Licensing

The code uses the [MIT license](LICENSE). The HDF5 file and study rows use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Attribute TCAD-Bench v1.1 contributors, link the dataset and license, and indicate changes.
