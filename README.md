# A Detection-Bias-Corrected Temporal Event-Stream Dataset for Dynamic Plant–Pollinator Link Prediction

This repository holds a ready-to-use version of the public H.J. Andrews Experimental Forest LTER plant–pollinator survey (Oregon, USA). The survey covers 2011–2018 and 2021, with 180 plots in 18 meadows, 147 plant species and 800 pollinator taxa.

We turned the survey into a **time-ordered list of weighted plant–pollinator visits** (an *event stream*), so that it can be used directly to train temporal graph neural networks and to predict future visits.

> **Paper:** M. Ghosh and A. Mukhopadhyay, *A Detection-Bias-Corrected Temporal Event-Stream Dataset for Dynamic Plant–Pollinator Link Prediction*, submitted to *Data in Brief*. DOI: **[to be added after publication]**

## The dataset in numbers

- **20,025** visits (events), recorded on **210** survey days over 3,662 days
- **4,532** different plant–pollinator pairs (3.85% of all possible pairs)
- Training, validation and test sets split by time: **15,948 / 2,166 / 1,911** events
- **1,389** watch sessions with minutes in which no visit was recorded

## Why this dataset is needed

Plant–pollinator data are usually shared as tables or as static networks. In these formats, we cannot see when a visit happened, how strong the evidence for it is, or how many visits the observers missed. To address this, each visit in our dataset has:

1. **a time stamp** in days (`tau`);
2. **an interaction score corrected for missed visits** (`confidence_posterior`). Observers record only part of the visits during a timed watch. We estimated this with a Poisson N-mixture model: observers record about one in seven visits (p̂ = 0.15; a finer search gives 0.17, 95% interval 0.125–0.210);
3. **a flowering score** (`confidence_flowering`), based on the total number of open flowers (stalks × flowers per stalk). A missing flowering count is treated as *unknown*, not as zero flowers;
4. **an edge weight** `c` = interaction score × flowering score.

## What is in this repository

| Path | What it contains |
|---|---|
| `data/processed/plant_pollinator_events.csv` | The main file: all 20,025 events (21 columns), with the set label `split` |
| `data/processed/events_train.csv`, `events_val.csv`, `events_test.csv` | The training, validation and test sets (20 columns each) |
| `data/processed/plant_pollinator_negative_events.csv` | Watch sessions (2014 onward) with minutes in which no visit was recorded; 615 of them have no visit at all |
| `notebooks/plant_pollinator_pipeline.ipynb` | One notebook that rebuilds everything from the two raw files: the processing (Algorithms 1–8), the technical validation and the Temporal Graph Network example |
| `results/` | Results of the checks (overdispersion test, bootstrap of p̂, change between the sets), Temporal Graph Network results and test-set predictions |
| `figures/` | Figures 1–3 of the paper |
| `paper_figures_code/` | The script that draws Figures 2 and 3 |

We do not copy the raw files here. They can be downloaded from the Environmental Data Initiative (see *Raw data* below).

## How to use the data

**Option 1: use the processed files directly.** You do not need to run any processing.

```python
import pandas as pd

train = pd.read_csv("data/processed/events_train.csv")
val   = pd.read_csv("data/processed/events_val.csv")
test  = pd.read_csv("data/processed/events_test.csv")

# one event = (time, plant, pollinator, weight)
print(train[["tau", "plant_id", "pollinator_id", "c"]].head())
```

**Option 2: rebuild everything in Google Colab.**

1. Download the two raw files, `SA02601_v6.csv` and `SA02602_v5.csv`, from EDI package `knb-lter-and.5216`.
2. Open `notebooks/plant_pollinator_pipeline.ipynb` in Colab (File → Upload notebook) and choose **Runtime → Run all**.
3. When the *Upload* button appears in Section 1, select the two raw files. The file names do not matter, because the notebook recognises the files by their columns.
4. The last cell downloads all outputs as one zip file. The whole run takes a few minutes on a normal CPU; no GPU is needed.

## How the dataset was made

The notebook follows the same eight steps as the paper:

1. **Read and check** the two raw files. The two files write dates differently, so each is read with its own date format.
2. **Separate** the observed visits from the watched minutes in which nothing was recorded.
3. **Collect** the repeated watch counts of each plot–year–plant–pollinator group. For example, a pair seen 0, 1, 0 and 2 times in four watches gives the counts (0, 1, 0, 2).
4. **Estimate** how often observers detect a visit, and the interaction intensity of each group (Poisson N-mixture model).
5. **Compute** the flowering score. For example, a plant with 5 stalks and 4 flowers per stalk has 20 open flowers.
6. **Join** the visits with the flowering records. If a value is missing, the latest earlier value is used, or 0.5 if there is none. These events are flagged.
7. **Build** the event stream: edge weight `c` and time stamp `tau`.
8. **Split** the events by time into 80% / 10% / 10%, so that no survey day is shared between two sets.

## Main columns

| Column | Meaning |
|---|---|
| `tau` | Days since the first survey date (2011-07-12). Use this as the time axis, not `WATCH`. |
| `plant_id`, `pollinator_id` | Species codes (147 plants, 800 pollinators) |
| `c` | Edge weight in [0, 1] = `confidence_posterior` × `confidence_flowering` |
| `c_adj` | The same weight, but with no zero values (each score is first moved to [0.05, 1]). Use it when zero weights are a problem. |
| `confidence_posterior` | Interaction score corrected for missed visits |
| `confidence_flowering` | Flowering score, scaled within each plant species |
| `is_imputed_flowering` | True when the flowering score came from an earlier record or the value 0.5 (5.96% of events) |
| `is_stalk_based_flowering` | True when flowers per stalk was filled with the species median (1.28% of events, mostly 2021) |
| `day_index` | Number of the survey day (0–209), for processing one day as one batch |
| `is_inductive` | True when the plant or the pollinator does not appear in the training set |
| `split` | `train`, `val` or `test` (main file only) |

Table 2 of the paper explains every column.

## Good practice

- Keep the time-based split, and do not shuffle events between the sets.
- Process all events of one survey day together, so that visits on the same day do not give each other away.
- Report results separately for known species (`is_inductive == False`) and for new species.
- Use `c` to rank or weight visits, not as an exact probability. It is useful to compare results with `c_adj`.
- A pair that was not recorded may still have interacted, because observers miss many visits.

## Example result: predicting future visits

We trained a Temporal Graph Network (TGN; Rossi et al., 2020, implemented in PyTorch Geometric) and compared it with two simple baselines. The values are for the test set; TGN values are the mean ± standard deviation over three seeds. AP is average precision.

| Test events and type of negative | TGN AP | Popularity AP | EdgeBank AP |
|---|---|---|---|
| All events, random negatives | 0.950 ± 0.004 | 0.915 | 0.762 |
| All events, historical negatives | 0.828 ± 0.020 | 0.769 | 0.453 |
| Known species, random negatives | 0.978 ± 0.002 | 0.982 | 0.845 |
| New species, random negatives | 0.858 ± 0.015 | 0.666 | 0.583 |

When all 800 pollinators are ranked for each test plant-day, TGN finds at least one true visitor in its top 10 for 85.5% of plant-days (Hit@10; Popularity: 83.7%), and finds 63.1% of the true visitors in its top 10 (Recall@10; Popularity: 59.1%).

## Raw data

H.J. Andrews Experimental Forest LTER, J.A. Jones, R.A. Hutchinson and V.W. Pfeiffer. *Plant-pollinator interactions in Willamette National Forest meadows.* Environmental Data Initiative, data package `knb-lter-and.5216` (CC BY 4.0).
<https://andlter.forestry.oregonstate.edu/data/abstract.aspx?dbcode=SA026>

## How to cite

If you use this dataset, please cite our paper (see `CITATION.cff`) and the raw data package above.

## Licence

- **Data** (`data/`, `results/`, `figures/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the same licence as the source data. See `LICENSE-DATA`.
- **Code** (`notebooks/`, `paper_figures_code/`): MIT. See `LICENSE`.

## Contact

Anirban Mukhopadhyay (corresponding author), Department of Computer Science and Engineering, University of Kalyani, Kalyani 741235, West Bengal, India. Email: anirban@klyuniv.ac.in
