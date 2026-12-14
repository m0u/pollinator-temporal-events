# A Detection-Bias-Corrected Temporal Event-Stream Dataset for Dynamic Plant–Pollinator Link Prediction

A reprocessed, machine-learning-ready version of the public H.J. Andrews Experimental Forest LTER plant–pollinator survey (2011–2018 and 2021; 180 plots in 18 meadows; 147 plant species; 800 pollinator taxa), released as a weighted, continuous-time event stream for temporal graph neural networks (TGNNs).

- **20,025** weighted plant–pollinator interaction events on 210 survey days (3,662 elapsed days)
- Detection-bias correction with a Royle-type Poisson N-mixture model (pooled detection probability p̂ = 0.15; finer-grid estimate 0.17, 95% bootstrap CI 0.125–0.210)
- Flowering weight from total floral display (stalks × flowers per stalk); missing flowering counts treated as unknown, not zero
- Day-aligned chronological split: **15,948 / 2,166 / 1,911** events (train / validation / test)
- Reference benchmark: a Temporal Graph Network (TGN) reaches test AP 0.950 against random and 0.828 against historical negatives

> Paper: *A Detection-Bias-Corrected Temporal Event-Stream Dataset for Dynamic Plant–Pollinator Link Prediction*, M. Ghosh and A. Mukhopadhyay (submitted to *Data in Brief*). DOI: **[add after publication]**

## Repository contents

| Path | Contents |
|---|---|
| `data/processed/plant_pollinator_events.csv` | Full event stream, 20,025 rows × 21 columns, including the `split` label |
| `data/processed/events_train.csv`, `events_val.csv`, `events_test.csv` | Day-aligned chronological partitions (20 columns each) |
| `data/processed/plant_pollinator_negative_events.csv` | Structural negatives: 1,389 watch sessions (2014 onward) with at least one minute without a recorded interaction; 615 had no interaction at all |
| `notebooks/plant_pollinator_pipeline.ipynb` | Reproduces everything from the two raw files: processing (Algorithms 1–8), technical validation, and the TGN benchmark |
| `results/` | Validation results (overdispersion test, bootstrap of p̂, drift and species turnover on this split), TGN results, and test-set predictions |
| `figures/` | Figures 1–3 of the paper |
| `paper_figures_code/` | Script that draws Figures 2 and 3 |

The raw source files are **not** redistributed here; download them from the Environmental Data Initiative (see *Raw data* below).

## Quick start

**Use the processed data** (no processing needed):

```python
import pandas as pd
train = pd.read_csv("data/processed/events_train.csv")
val   = pd.read_csv("data/processed/events_val.csv")
test  = pd.read_csv("data/processed/events_test.csv")
# one event = (tau, plant_id, pollinator_id, c)
print(train[["tau", "plant_id", "pollinator_id", "c"]].head())
```

**Reproduce the dataset and the benchmark** in Google Colab:

1. Download the two raw files (`SA02601_v6.csv`, `SA02602_v5.csv`) from EDI package `knb-lter-and.5216`.
2. Open `notebooks/plant_pollinator_pipeline.ipynb` in Colab (File → Upload notebook) and choose **Runtime → Run all**.
3. Upload the two raw files when the *Upload* button appears in Section 1.
4. The last cell downloads all outputs as a zip. The full run takes a few minutes on a CPU; no GPU is needed.

## Key columns

| Column | Meaning |
|---|---|
| `tau` | Elapsed days since the first survey date (2011-07-12); use this as the time axis, not `WATCH` |
| `plant_id`, `pollinator_id` | Species codes (147 plants, 800 pollinators) |
| `c` | Edge weight = `confidence_posterior` × `confidence_flowering`, in [0, 1] |
| `c_adj` | Floored edge weight (components rescaled to [0.05, 1]); recommended when zero weights are undesirable |
| `confidence_posterior` | Detection-corrected interaction intensity, normalized log(1 + λ̂) |
| `confidence_flowering` | Flowering score: log total floral display, min–max scaled within species |
| `is_imputed_flowering`, `is_stalk_based_flowering` | Flags for flowering fallbacks (5.96%) and 2021 stalk-based estimates (1.28%) |
| `day_index` | Survey-day index (0–209) for day-level batching |
| `is_inductive` | True when the plant or pollinator never occurs in training |
| `split` | `train`, `val` or `test` (full file only) |

The paper (Table 3) documents every column.

## Recommended use

- Keep the chronological split and do not shuffle across partitions.
- Process all events of one survey day as a single batch, so same-day events do not inform each other.
- Report transductive (`is_inductive == False`) and inductive results separately.
- Treat `c` as a relative weight, not a calibrated probability; compare results with `c_adj`.
- Unrecorded pairs are not necessarily true absences: detection is imperfect (about one in six visits is recorded).

## Benchmark (test partition, TGN mean ± SD over 3 seeds)

| Test events / negatives | TGN AP | Popularity AP | EdgeBank AP |
|---|---|---|---|
| All events, random negatives | 0.950 ± 0.004 | 0.915 | 0.762 |
| All events, historical negatives | 0.828 ± 0.020 | 0.769 | 0.453 |
| Seen species, random negatives | 0.978 ± 0.002 | 0.982 | 0.845 |
| New species, random negatives | 0.858 ± 0.015 | 0.666 | 0.583 |

Top-10 ranking of all 800 pollinators per test plant-day: Hit@10 0.855 (Popularity 0.837), Recall@10 0.631 (0.591).

## Raw data

H.J. Andrews Experimental Forest LTER, J.A. Jones, R.A. Hutchinson and V.W. Pfeiffer. Plant-pollinator interactions in Willamette National Forest meadows. Environmental Data Initiative, data package `knb-lter-and.5216` (CC BY 4.0).
<https://andlter.forestry.oregonstate.edu/data/abstract.aspx?dbcode=SA026>

## Citation

If you use this dataset, please cite the paper (see `CITATION.cff`) and the raw data package above.

## Licence

- **Data** (`data/`, `results/`, `figures/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), following the licence of the source data. See `LICENSE-DATA`.
- **Code** (`notebooks/`, `paper_figures_code/`): MIT. See `LICENSE`.

## Contact

Anirban Mukhopadhyay (corresponding author), Department of Computer Science and Engineering, University of Kalyani, India — anirban@klyuniv.ac.in
