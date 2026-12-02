# Data

## Included

`survexp_us.csv` — the US population life table shipped with the R `survival` package
(`survival::survexp.us`): daily death rates by single year of age (0–109), sex and calendar year
(1940–2014), converted to annual rates. Used as the baseline for deaths from other causes.

## Downloaded by `R/01_data.R` (open access, NCI Genomic Data Commons)

| File | GDC file id | Content |
|---|---|---|
| `TCGA-CDR-SupplementalTableS1.xlsx` | `1b5f413e-a8d1-4d10-92eb-7c4ae739ed81` | TCGA Pan-Cancer Clinical Data Resource (Liu et al., 2018): survival times and curated endpoints |
| `EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv` | `3586c0da-64d0-4b74-a449-5ff4d9136611` | PanCanAtlas batch-corrected RNA-seq, 20,531 genes |
| `merged_sample_quality_annotations.tsv` | `1a7d7be8-675d-4e60-a105-19d4121bdebf` | PanCanAtlas sample quality flags |

Files are fetched from `https://api.gdc.cancer.gov/data/<file id>`. The script checks each file's
size against the GDC files API and resumes broken downloads. SHA-256 checksums of the files used
are in `results/gdc_files.sha256`. No access approval is needed; these are open-access data.

## Derived variables

- **Cause of death.** From the CDR disease-specific survival indicator `DSS` for patients who died
  (`OS = 1`): `DSS = 1` cancer death, `DSS = 0` death from another cause, `DSS` missing = cause
  unknown.
- **Stage.** AJCC pathologic stage (clinical stage when pathologic is missing), grouped as early
  (I–II), late (III–IV) or unknown.
- **Expression.** Primary tumours (sample type 01), one aliquot per patient, flagged aliquots
  removed, `log2(x + 1)`. Genes are screened if fully observed, median ≥ 1 and interquartile range > 0.

This repository contains only aggregate results; no patient-level data are redistributed.
