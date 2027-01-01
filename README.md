# Heterogeneous temporal graph construction from ICU records for antimicrobial resistance modelling

Code and aggregate results for the paper "Heterogeneous Temporal Graph
Construction from ICU Electronic Health Records for Antimicrobial Resistance
Modelling: A Validated Pipeline on MIMIC-IV v3.1".

Authors: Venkata Reddy Pammi and Yerragudipadu Subbarayudu,
Koneru Lakshmaiah Education Foundation (KLEF), Hyderabad, India.

## Contents

| File | Purpose |
|---|---|
| `resistnet_pipeline.py` | Cohort selection, graph construction, validation checks, proxy task and sensitivity analyses on MIMIC-IV v3.1 |
| `resistnet_pipeline_eicu.py` | The same pipeline on eICU-CRD v2.0 |
| `results_for_paper.json` | Aggregate results of the MIMIC-IV run reported in the paper |
| `results_eicu.json` | Aggregate results of the eICU-CRD run reported in the paper |
| `bq_pull_mimiciv.py`, `bq_pull_eicu.py` | Optional: pull the source tables from BigQuery instead of the PhysioNet files. Set `BILLING_PROJECT` to your own Google Cloud project. |

## Data

No patient data are in this repository, and none may be added.
Both databases must be obtained from PhysioNet by each user:

- MIMIC-IV v3.1: https://physionet.org/content/mimiciv/3.1/
- eICU-CRD v2.0: https://physionet.org/content/eicu-crd/2.0/

Access needs a credentialed PhysioNet account and a signed data use agreement.

## Running

```
pip install -r requirements.txt
python resistnet_pipeline.py      --data PATH/mimiciv-3.1  --out PATH/resistnet_results
python resistnet_pipeline_eicu.py --data PATH/eicu-crd-2.0 --out PATH/resistnet_eicu
```

Each run writes an aggregate results file. Organism, drug and organism-drug
groups with fewer than 10 records are left out of the shared tables.
Patient-level outputs (`instances.csv`, `nodes.csv`, `edges.csv`, the folder
`graph_local_do_not_share`) stay on the local machine and must not be
uploaded here.

## Licence

MIT, see `LICENSE`.
