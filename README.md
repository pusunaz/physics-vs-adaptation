# Physics-Informed Data vs. Unsupervised Adaptation Under Speed Shift

Code and results for the paper

> P. Sun, I. Alvarez Funcke, J. Han, and A. Archenti, "Comparing Physics-Informed Data and Unsupervised Adaptation for
> Cross-Speed Fault Diagnosis," submitted to *Sensors* (MDPI).

The study trains a fixed network per dataset on one operating speed and tests it on the other. Two physics-informed
data techniques, order normalization (**O**) and simulated faults (**S**), are switched on or off, which gives four
training configurations. Every trained model is scored twice on the same target units, with frozen batch-normalization
statistics (**F**) and after AdaBN (**A**). The repository reproduces

| Paper item | Script | Output |
|---|---|---|
| Table 2, AUROC of every configuration | `scripts/evaluate.py` | `results/auroc.json`, `results/auroc.md` |
| Fig. 2, values of the effects of O, S and AdaBN with 95 % intervals | `scripts/evaluate.py` | `results/effects.json` |
| Table 4 and Fig. 5, data properties ρ, ρ_sim, J, G, SH | `scripts/data_properties.py` | `results/properties_<dataset>.json` |

The scripts compute the plotted values, and the figures themselves are not redrawn. Section 6 lists which results can
be reproduced without the labeling-machine data.

## Repository layout

```
fdiag/                 dataset modules (data preparation, simulated faults, network, training, AdaBN)
  common.py            paths, deterministic mode, WDCNN, AdaBN
  paderborn.py         Paderborn bearings, envelope order spectrum + WDCNN
  fraunhofer.py        Fraunhofer unbalance, order spectrum + WDCNN
  labeler.py           labeling machine, sessions, simulated faults, training
  labeler_model.py     per-position 1D-CNN-BiLSTM with envelope-spectrum branch
  bp_500_1000_n10240.npy  |H(f)|^2 of the 500 to 1000 Hz band-pass (labeler.bandpass_response())
scripts/
  prepare_data.py      caches for Paderborn and Fraunhofer
  train.py             trains the four configurations and stores F and A scores
  evaluate.py          Table 2 and effects with paired bootstrap intervals
  bootstrap_weights.py bootstrap resampling of the target units
  data_properties.py   Table 4
data/paderborn_records.txt   record order of the Paderborn cache
results/               predictions of all 960 trained models, bootstrap weights, evaluation outputs
run_all.sh             full reproduction
```

## 1. Quick check without GPU or data

The predictions of all trained models are included in `results/predictions`, so Table 2 and the effects of Fig. 2
can be recomputed in a few seconds.

```bash
pip install numpy
python scripts/evaluate.py
```

The values in `results/auroc.md` are those of Table 2.

## 2. Environment

Training and the data properties need a CUDA GPU. The results were computed on one NVIDIA RTX 4080 with Python 3.12, PyTorch 2.6.0 (CUDA 12.4) and the package versions in
`requirements.txt`.

```bash
conda create -n fdiag python=3.12 -y && conda activate fdiag
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## 3. Data

All data go under `data/`. The paths can be changed with environment variables.

| Variable | Default | Meaning |
|---|---|---|
| `FDIAG_DATA` | `data/` | root of the datasets and caches |
| `FDIAG_OUT` | `outputs/` | predictions written by `train.py` |
| `FDIAG_PU_SPLITS` | `$FDIAG_DATA/bearing-data-leakage/data/splits/paderborn/eval` | folder with `run_<r>.parquet` |
| `FDIAG_LAB` | `$FDIAG_DATA/labeler` | root of the labeling-machine recordings |

`data/paderborn_records.txt` belongs to the code and is always read from the repository, also when `FDIAG_DATA` points
elsewhere.

**Paderborn** (KAt Bearing DataCenter, Paderborn University).
Download the files of the 17 bearings K001 to K006, KA04, KA15, KA16, KA22, KA30, KI04, KI14, KI16, KI17, KI18 and KI21
from the [data sets and download page](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download)
and place them as `data/paderborn/raw/<bearing>/<file>.mat`, for example `data/paderborn/raw/KA04/N09_M07_F10_KA04_1.mat`.
The bearing-wise splits are those of Vieira et al. and come from their repository.

```bash
git clone https://github.com/gama-ufsc/bearing-data-leakage data/bearing-data-leakage
git -C data/bearing-data-leakage checkout 4c9fd8cb3cf9d5aa4ef2b653cb314a0727e12f3d
```

**Fraunhofer** (Mey et al., Fraunhofer EAS, CC BY 4.0).
Download `fraunhofer_eas_dataset_for_unbalance_detection_v1.zip` of version 151.2 from
[Fordatis](https://fordatis.fraunhofer.de/handle/fordatis/151.2) (doi:10.24406/fordatis/65.2) into `data/fraunhofer/`.
Its SHA-256 is `75b6641242ecf11f8d2093ba768415f05067226538d0061f9cbfb71dd3d9e640`.

**Labeling machine.** The industrial recordings are not public. They can be requested from the corresponding author
(pus@kth.se) and are shared subject to approval by AstraZeneca. The code expects the folder structure
`data/labeler/Baseline_1/<B1 | B1_BD1 | B1_TA1 | B1_TL3>/<75 PPM | 120 PPM>/Position <1-3>/<X | Y | Z>-axis/`, where
B1 holds the healthy recordings. Each file is one axis of one recording. Its name starts with the recording index or
ends with `_<index>.txt`, header lines start with `%` and may contain `Date: dd-Mon-yy HH:MM:SS`, and every other line
holds one sample.

Build the caches (a few minutes each):

```bash
python scripts/prepare_data.py PU
python scripts/prepare_data.py FH
```

## 4. Training and evaluation

```bash
python scripts/train.py PU N15toN09 --reps 5-104     # Vieira splits 5 to 104
python scripts/train.py PU N09toN15 --reps 5-104
python scripts/train.py FH LH --reps 0-9             # seeds 0 to 9
python scripts/train.py FH HL --reps 0-9
python scripts/train.py LAB B1_75to120 --reps 0-9
python scripts/train.py LAB B1_120to75 --reps 0-9
python scripts/evaluate.py --pred outputs/predictions --out outputs
```

Each call trains the four configurations o0s0, o1s0, o0s1 and o1s1 and writes the target scores with frozen BN
statistics (`P_F`) and after AdaBN (`P_A`) to `outputs/predictions/<dataset>/<direction>/<cell>_<rep>.npz`. Training all
960 models took about 2 hours on one RTX 4080. `run_all.sh` runs every step, including the data properties.

```bash
python scripts/data_properties.py PU     # also FH and LAB
```

`results/boot_weights.npz` holds the bootstrap resampling used in the paper. `scripts/bootstrap_weights.py` rebuilds it
from the prepared data.

The data properties are written as JSON with the following keys. Directions and speeds name the source domain, so
"lower / higher source speed" in Table 4 corresponds to N09 / N15, L / H and 75 / 120.

| Table 4 row | Key | Field |
|---|---|---|
| Peak ratio ρ | `peak <source speed>` | `rho` (geometric mean over fault sub-types) |
| Sim. peak ratio ρ_sim | `peak <source speed>` | `rho_sim` |
| Index J | `J <direction>` (labeler `J <direction> S<position>`) | value |
| \|G\| and SH (decades) | `shift <direction>` (labeler `shift <direction> S<position>`) | `G`, `SH` with 95 % intervals `G_ci`, `SH_ci` |

## 5. Determinism

Training uses fixed seeds and PyTorch's deterministic mode with `warn_only=True`, so operations without a
deterministic CUDA implementation (for example `torch.median`) raise a warning instead of an error. With the same GPU
and software versions the predictions are expected to match those in `results/predictions`. Other GPUs or library
versions can change the last digits of the scores and slightly change the AUROC values. The Paderborn record order in
`data/paderborn_records.txt` fixes the assignment of records to training batches.

## 6. What can be reproduced without the labeling-machine data

| Result | Paderborn | Fraunhofer | Labeling machine |
|---|---|---|---|
| Table 2 and Fig. 2 from the shipped predictions | yes | yes | yes |
| Retraining and new predictions | yes | yes | data on request |
| Table 4 | yes | yes | data on request |

## Citation

```bibtex
@article{sun2026physics,
  author  = {Sun, Pu and Alvarez Funcke, Iley and Han, Jihui and Archenti, Andreas},
  title   = {Comparing Physics-Informed Data and Unsupervised Adaptation for Cross-Speed Fault Diagnosis},
  journal = {Sensors},
  note    = {submitted},
  year    = {2026}
}
```

## License

The code is released under the MIT License. The datasets keep the licenses of their providers.
