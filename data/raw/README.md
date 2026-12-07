# Raw Data — Download Instructions

This folder is intentionally empty. The raw ChEMBL bioactivity data are not redistributed in this repository and must be downloaded once.
The curated dataset and pretrained checkpoints used in the paper are archived on Zenodo
([10.5281/zenodo.21731945](https://doi.org/10.5281/zenodo.21731945)); use them if you only want to reproduce the downstream analysis.

## Targets

Download the bioactivity table of each target below from [ChEMBL](https://www.ebi.ac.uk/chembl/) (human targets, `IC50` activities):

| Endpoint | ChEMBL target ID | Expected file name |
|----------|------------------|--------------------|
| AR | CHEMBL1871 | `CHEMBL1871 (Androgen receptor) - IC50.csv` |
| CYP19A1 | CHEMBL1978 | `CHEMBL1978 (Aromatase (CYP19A1)) - IC50.csv` |
| ESR1α | CHEMBL206 | `CHEMBL206 (Estrogen receptor alpha (ESR1)) - IC50.csv` |
| ESR2β | CHEMBL242 | `CHEMBL242 (Estrogen receptor beta (ESR2)) - IC50.csv` |
| HSD11B1 | CHEMBL4235 | `CHEMBL4235 (11-beta-HSD1 (HSD11B1)) - IC50.csv` |
| PPARγ | CHEMBL235 | `CHEMBL235 (PPAR-gamma (PPARG)) - IC50.csv` |

## Steps

1. Open the target page in ChEMBL (for example `https://www.ebi.ac.uk/chembl/target_report_card/CHEMBL1871/`) and open its bioactivities.
2. Apply the retrieval filters used in the paper: `Standard Type = IC50`, `Target Organism = Homo sapiens`, `Standard Relation = "="`, and `Assay Confidence Score ≥ 7`. Download the table as CSV (comma or semicolon separated; Notebook 01 detects the delimiter).
3. Keep at least these columns: `Molecule ChEMBL ID`, `Smiles`, `Standard Type`, `Standard Relation`, `Standard Value`, `Standard Units`, and `Assay Confidence Score`.
4. Save the files with the names in the table above in the folder set as `paths.raw_data_root` in `config.yaml`.

## Processing applied by Notebook 01

- Standard relation and units are re-checked (`allowed_relations` and `allowed_standard_types` in `config.yaml`), and values are converted to nM
- Largest organic fragment, canonical SMILES, duplicates resolved by the median IC50
- Clean-margin labels: active if IC50 ≤ 1,000 nM, non-active if IC50 ≥ 10,000 nM, intermediate values removed

ChEMBL is updated regularly, so a new download may differ slightly from the release used in the paper. For exact reproduction of the reported numbers, use the curated dataset from Zenodo.
