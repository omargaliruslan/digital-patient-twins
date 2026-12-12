# Data card - UCI Heart Disease (4 sites)

| | |
|---|---|
| Source | UCI Machine Learning Repository, dataset id 45 "Heart Disease", https://archive.ics.uci.edu/dataset/45/heart+disease |
| DOI | 10.24432/C52P4X |
| Creators | Andras Janosi (Hungarian Institute of Cardiology, Budapest), William Steinbrunn (University Hospital Zurich), Matthias Pfisterer (University Hospital Basel), Robert Detrano (V.A. Medical Center Long Beach and Cleveland Clinic Foundation) |
| Introductory paper | Detrano R. et al. International application of a new probability algorithm for the diagnosis of coronary artery disease. *Am J Cardiol* 1989;64:304-310 |
| License | CC BY 4.0 (redistribution with attribution allowed) |
| Files used | `processed.cleveland.data` (303), `processed.hungarian.data` (294), `processed.switzerland.data` (123), `processed.va.data` (200) |
| Privacy | Names and social-security numbers were replaced by dummy values by the donors; the 14-attribute processed files contain no identifiers |

## Provenance and integrity
The UCI host could not be reached from the build environment. The four files were therefore taken from a public GitHub
mirror. Their git blob hashes are identical to the most common version among 67-95 independent public copies of each file,
which identifies them as the canonical UCI files. SHA-256 checksums are pinned in `src/data/load.py`, and
`tests/test_core.py::test_raw_files_match_uci_checksums` verifies them. `download(force=True)` re-fetches from UCI and
re-checks the checksums.

## Cleaning decisions (`src/data/load.py::clean`)
* `?` → missing. Cholesterol = 0 and resting BP = 0 → missing. A value of 0 is physiologically impossible and is used as a
  missing code: all 123 Swiss cholesterol values and 49 of the VA values are 0.
* `ca` and `thal` dropped: more than 50% missing outside Cleveland.
* Missing `slope` → its own category 0 = "unknown" (190 of 294 Hungarian patients).
* Target `disease` = 1 if `num` > 0 (>50% diameter narrowing in any major vessel on angiography).
* Exact duplicate rows removed (1 in the development cohort, 1 in the external cohort).

## Known limitations
* The data was collected in the 1980s, from patients referred for angiography. It is not a screening population.
* 70% of the development cohort are men. Only 177 women, and only 11 disease cases among women under 55.
* Sites differ in coding and missingness. ST slope "unknown" marks the Hungarian site, which makes it a proxy for hospital and age.
* Race and ethnicity are not recorded, so fairness can only be studied by sex and age.
