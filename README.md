# Code for "Long chain approximation for base catalyzed silicone depolymerization"

Shubhi Shukla, CHE 542, University of Southern California.
This folder has all the code behind the communication and its Electronic Supplementary Information (SI). If you run the scripts in order you get every figure and table in both documents. Nothing is fitted and nothing has to be uploaded.

## What the code does

Gavalas (1966) showed that you can leave initiation and termination out of the balance for active species. The active species then come from A(p) r = 0, and the chains obey a closed set of equations. We first tested this on hexadecane cracking. The communication applies it to base catalyzed depolymerization of polydimethylsiloxane (PDMS). There, active silanolate ends swap protons, bite back to release rings D_k, and redistribute chain length.

## Contents

```
LCA_code/
  README.md
  requirements.txt
  phase2_lca_silicone.py        silicone model, 4 tests, main run, cyclic spectra
  phase1_lca_hexadecane.py      hexadecane model of SI section S2
  make_article_figures.py       redraws Fig. 1 and Fig. 2 of the article
  hexadecane_error_test/
    lca_hexadecane.py           hexadecane model module
    full_model.py               hexadecane model without the LCA, error against nu
  paper/                        article and SI (Word and PDF)
  figures/                      reference copies of article Figs. 1 and 2
  notebooks/
    CHE542_Phase1_LCA_NoFitting_Colab.ipynb
    CHE542_Phase2_LCA_NoFitting_Colab.ipynb
  expected_output/              console logs of a reference run of each script
```

## Requirements

Python 3 with numpy, scipy, pandas, matplotlib and openpyxl (see requirements.txt). A standard laptop is enough. Install with `pip install -r requirements.txt`.

## How to run

Run each command from inside this folder.

| Command | Time | Result |
|---|---|---|
| `python phase2_lca_silicone.py` | about 3 min | tests, Tables S5 to S11, `Phase2_no_fitting_results.xlsx`, `p2_mwd.png`, `p2_moments.png`, `p2_spectrum.png` |
| `python phase1_lca_hexadecane.py` | under 1 min | SI Tables S2 to S4, `Phase1_no_fitting_results.xlsx`, `fig1_no_fitting.png` |
| `python make_article_figures.py` | about 1 min | `article_fig1_mwd.png`, `article_fig2_error.png` (reference copies are in `figures/`) |
| `cd hexadecane_error_test && python full_model.py` | about 1 min | hexadecane error against nu |

In phase2_lca_silicone.py the switch `RUN_FULL_MODEL = True` controls Test 4 (the full model without the LCA, about 2 minutes). Set it to False for a quick run.

## Map from the paper to the code

| Item | Produced by |
|---|---|
| Article Fig. 1, chain length distributions with and without redistribution | `make_article_figures.py` (also `p2_mwd.png`) |
| Article Fig. 2, error of the LCA against nu | `make_article_figures.py`, with silicone values from Test 4 and hexadecane values from `full_model.py` |
| Article Tables 1 and 2 | `phase2_lca_silicone.py` (results table and cyclic spectrum) |
| SI Table S2 to S4, hexadecane | `phase1_lca_hexadecane.py` |
| SI Table S5, numerical tests | `phase2_lca_silicone.py` (Tests 1 to 3) |
| SI Table S6, error against the full model | `phase2_lca_silicone.py` (Test 4) |
| SI Tables S7 to S11, parameters, ring weights, spectra, distillate comparison | `phase2_lca_silicone.py` |

## Expected numbers

These come from `expected_output/phase2_run.log` and `expected_output/hexadecane_full_model_run.log`.

| Quantity | Value |
|---|---|
| D4 share of rings as formed, no tuning | 52.5 percent (number basis) |
| D3, D4, D5 shares, normalized, 150 C | 2.9, 61.8, 35.3 percent |
| PDI at X = 0.9, moderate redistribution | 4.11 |
| PDI at X = 0.9, no redistribution | 9.46 |
| Silicone error at nu = 4.11e4 (linear chains) | 5.1e-5 |
| Silicone error at nu = 8.3 (linear chains) | 2.2e-1 |
| Hexadecane error at nu = 1.03e3 (paraffins) | 1.1e-3 |
| Constant C in error = C / nu | about 1.8 silicone, about 1.1 hexadecane |

The last digits can differ a little with other versions of scipy.

## Notes and limits

* Ring weights come from measured equilibrium constants (Carmichael and Winger 1965, Wright 1973), as described in SI section S6.
* The two Colab notebooks hold the same code split into cells. The part of the silicone analysis that uses measured constants runs only in the .py script.
* The Fig. 2 error values are typed into `make_article_figures.py` from the logs, because Test 4 and the hexadecane test take a few minutes to run.
* Colab notebooks
  * First stage (hexadecane) https://colab.research.google.com/drive/1sF7sAcu-rxCtXsPyZktZ2Vs6W7_tGjRN?usp=sharing
  * Silicone https://colab.research.google.com/drive/1guwl9kxpyRZozddGzv6vPD0AgqAN2uYA?usp=sharing

## Data availability

This repository is the data availability statement of the communication. It holds all code, both notebooks, the validation tests, the logs of reference runs, the figures, the article and the SI. No experimental data were generated.

Repository https://github.com/shubhishukla8176-arch/LCA-silicone-depolymerization

## Contact

shubhis@usc.edu
