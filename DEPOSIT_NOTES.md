# Deposit notes — Müntz–Legendre fPINN (v5)

Prepared 2026-12-10. **Nothing has been uploaded anywhere. No DOI or
repository URL exists yet.** This folder (`paper-muntz-fpinn/deposit/`)
is the GitHub-ready repository root and the source of the verification
bundle `muntz-fpinn-v5-verification.zip` (2.6 MB, md5
`13c678e91314f24f846aa207f39b1563`, `zip -T` OK, 127 files).

## Licence — TBD before publishing

No licence file is included. `.zenodo.json` carries
`"license": "other-open"` as an explicit placeholder, and `README.md`
states the licence is to be confirmed. **Proposed: MIT.** The user must
confirm a licence before the GitHub repo goes public and before the
Zenodo release; once confirmed, add the licence file (e.g. `LICENSE`)
and set the real licence id in `.zenodo.json`.

## Step 1 — GitHub (living repository)

1. On github.com, create a new **public** repository. Suggested name:
   `muntz-legendre-fpinn` (suggestion only — no such repository exists
   yet; do not assume the name is free or taken).
2. From this folder:
   ```
   git init
   git add .
   git commit -m "v1.0: manuscript v5 + code and results for the Müntz–Legendre fPINN paper"
   git branch -M main
   git remote add origin https://github.com/<user>/muntz-legendre-fpinn.git
   git push -u origin main
   ```
   (The git identity is not configured on this machine and the GitHub
   CLI is not logged in, so this step runs on the user's machine or
   after `gh auth login`.)
3. Create release **v1.0** on GitHub (tag `v1.0`, title "v1.0", notes:
   "Code and data for the v5 manuscript, prepared for submission to
   the Journal of Computational Physics").

## Step 2 — Zenodo (archived release with DOI)

1. Log in to Zenodo (zenodo.org) with the account that should own the
   record.
2. Link the GitHub account: Zenodo → account Settings → GitHub, and
   flip the switch **on** for the `muntz-legendre-fpinn` repository.
3. Create the GitHub release v1.0 (step 1.3 above). Zenodo then
   archives the release automatically and mints a DOI (e.g.
   `10.5281/zenodo.NNNNNNN`). The `.zenodo.json` in this folder
   supplies the title, creators, description, keywords and licence
   placeholder for the record.
4. Check the Zenodo record: title, both authors with affiliations,
   description, and that the uploaded files match this tree.

## Step 3 — Insert the DOI in the manuscript and recompile (one pass)

1. In `paper-muntz-fpinn/paper_v5/muntz_legendre_fpinn.tex`, line 746,
   replace `[PUBLIC DEPOSIT URL — to be inserted once the deposit is
   live]` with the Zenodo DOI URL
   (e.g. `https://doi.org/10.5281/zenodo.NNNNNNN`).
2. Copy the edited `.tex` to
   `your_files/muntz-legendre-fpinn-v5/muntz_legendre_fpinn.tex`.
3. Recompile the v5 PDF **once** (this single pass also picks up the
   line-73 fix, already in the `.tex`: "publicly available in the
   public code repository"): `pdflatex` × 3 in `paper_v5/`, then copy
   the PDF to `your_files/muntz-legendre-fpinn-v5/`. TeX Live was
   reinstalled on 2026-12-10 for this (see below); do not recompile
   before the DOI is inserted.
4. Also update the citation placeholder in `README.md`
   ("DOI: [to be added after the Zenodo archiving of the first
   release]") and push the change to GitHub (it will be picked up by
   the next Zenodo release, not v1.0).

## What is in this tree

- `README.md` — GitHub readme (title, authors, status, layout,
  environment, quick checks, citation with DOI placeholder).
- `tex/` — v5 manuscript sources (`.tex`, all `tab_*.tex`, all
  `fig_*.png`, compiled PDF, `CONVERSION_NOTES.md`). md5-verified
  identical to `paper_v5/`.
- `code/original_code/fractional_pinn_code/` — the original code as
  received, verbatim except for the removal of `__pycache__/`
  bytecode (not source).
- `code/theory/`, `code/graded/`, `code/newex/` — worker scripts,
  JSON results and reports. Excluded from the workers' folders:
  `__pycache__/`, `*.log` (except the two fresh reproduction logs in
  `code/theory/`, see below), `scratch_baseline/` and
  `scratch_check/` (duplicate draft compilations),
  `test_fragment.*` scaffolding, TeX Live install logs.
  `code/graded/build_operators.py` is a superseded literal
  reimplementation — audit trail only, not used for any reported
  number.
- `results/README.md` — pointer to the per-run result files under
  `code/` (no duplication).
- `CONSOLIDATED_REPORT.md`, `README_VERIFICATION.md`,
  `INTEGRATION_NOTES.md`, `REVIEW_NOTES_v3.md` — reports and notes.
- `.zenodo.json` — Zenodo metadata (licence placeholder `other-open`,
  upload type `software`).
- `muntz-fpinn-v5-verification.zip` — the verification bundle (this
  tree minus this file, plus `README.md`/`.zenodo.json`).

## Quick check performed on this tree (2026-12-10)

`python3 code/theory/verify_lambda.py` (venv torch 2.14.1+cpu),
exit 0 in 54.3 s. The sweep portion resumed the 45 already-computed
(mu, N) pairs from the copied `lambda_N.json`; the Λ₂₄ reproduction
against the original `ml_matrix` (dps=150) was freshly recomputed:

| μ | reproduced Λ₂₄ | expected |
|---|---:|---:|
| 0.3 | 2.27871e+06 | 2.28e6 |
| 0.5 | 9658.34 | 9.66e3 |
| 0.7 | 1.70994e+06 | 1.71e6 |
| 1/√2 | 3.19578e+06 | 3.20e6 |
| 1.5 | 3.12297e+07 | 3.12e7 |

Logs: `code/theory/verify_lambda_rerun_20261210.log` (stdout of this
run) and `code/theory/verify_lambda.log` (the script's own log).

## TeX Live status (2026-12-10)

`pdflatex` was absent after a VM replacement. Reinstalled via
`apt-get update` (azure mirror only; the cogentco URI was stripped
from the single DEB822 stanza — deleting the whole URIs line breaks
the file, see `texlive_reinstall_20261210.log`) followed by the
install of `texlive-latex-base texlive-latex-recommended
texlive-latex-extra texlive-fonts-recommended texlive-pictures
lmodern texlive-lang-french texlive-science`. The OS-intent replay
process was concurrently installing the same packages and holding
the dpkg frontend lock, so the install ran as a retry loop
(`texlive_install_retry.sh` / `.log`). Verified: pdfTeX
3.141592653-2.6-1.40.25 (TeX Live 2023/Debian), one-page elsarticle
test compile exit 0, `elsarticle.cls` in `~/texmf`,
`pdftex.map` present. The v5 manuscript was **not** recompiled — that
waits for the DOI insertion (one pass, fix + URL together).

## File inventory (size in bytes, md5, path)

Inventory covers all files in this tree except this file itself and `muntz-fpinn-v5-verification.zip` (listed separately above).

1364  f5170bb337483eff58c00098379892b2  ./.zenodo.json
16400  5df5f04b0a1c694949cb0eb129a4c8df  ./CONSOLIDATED_REPORT.md
6356  e27a9efcc2c7777ab8effce987a0c2df  ./INTEGRATION_NOTES.md
6580  589ac746cb68b537657c490e9515244b  ./README.md
4928  c5bfbe6cff71d8295157aca56dc7d62f  ./README_VERIFICATION.md
5504  86529086859ab5d78477970d794bd11e  ./REVIEW_NOTES_v3.md
15933  62a9fc56016f143e67de8458f9d6e6be  ./code/graded/GRADED_REPORT.md
9700  c9bb00fef9253b149ff863b8891e10e8  ./code/graded/build_graded_operators.py
11145  ea5a651763995f37b761e1c6b74b321e  ./code/graded/build_operators.py
935  2ffc2d0aa0bbe23ea7dd559356ba6d50  ./code/graded/check_quickstart.py
1390  4e6d6e08ac178347d4a7ff986e2de053  ./code/graded/crosscheck_B.py
2113  308ebed354ba72de1238a0fec0372dee  ./code/graded/debug_V.py
1307  099a4ab0b7d1eb999438ace1e30a2f85  ./code/graded/diag_pi2.py
12269  9a9396eb1a8e27d0bec0e09dd7261bd8  ./code/graded/graded_operator_diagnostics.json
81010  d1d3829830b05964d0e679327f06315e  ./code/graded/graded_operators.npz
4255  cf513a2efe2d77c5fa9587dca3b442a5  ./code/graded/remark_fragment.tex
3614  b167566fe642881428209c0aaf67d6c1  ./code/graded/reproduce_lambda.json
1464  564b49e86851c41aacaa5f44c5106848  ./code/graded/reproduce_lambda.py
17032  7e65290f60864ab3db4b622f0bd2fb8c  ./code/graded/results.json
2461  3a102bba58e65f109a8ceb0d75689507  ./code/graded/results_ext_A.json
2450  3fe968a5d5370ed2758281c7ddc1e81d  ./code/graded/results_ext_C1.json
2414  4536342cdbf8bc48c6b5b0e8e4a8291a  ./code/graded/results_ext_C2.json
2458  5d264d7400358e70f82d1b7ad2dc8931  ./code/graded/results_ext_D.json
2069  863550ca6373bb485e9e37eb79897194  ./code/graded/results_w1.json
2063  27c9a3df39c9c18213cbeccc4fdc89b3  ./code/graded/results_w2.json
2079  7c7fae68d8110776cac00f56f80714b3  ./code/graded/results_w3.json
1054  f433b7797fde10d5b2778de5d31e69dd  ./code/graded/results_w4.json
1988  fe1a96bc4cbfe053ee5bf3848ec19693  ./code/graded/tab_nodes.tex
3438  0efd4222c7ca891528f7c363eec9bc3d  ./code/graded/test_pivoted_lu.py
2524  05387f392a69e3caf7e9beb7d6f4b8b5  ./code/graded/test_square_legendre.py
2005  c56316adb8d417262d046af6727839f2  ./code/graded/train_cells.py
15651  2c009139f88b6500bb8c041d49a7591f  ./code/newex/NEWEX_REPORT.md
5166  f15815d378d473fec7b58cf93afd8d2a  ./code/newex/baseline_reproduction.json
6407  9958f943e3a089d9b9876d524ac956fc  ./code/newex/exact2d.py
4209  8f02096b637c7eda892ddaccaf732e36  ./code/newex/exact2d_check.json
1306  ad795a8086f89d32c186bbaef983f58c  ./code/newex/exact_solution_mu0.5.npz
1306  8889a8041c6c0d8d8ea9f15474116f2b  ./code/newex/exact_solution_mu0.7.npz
68310  b670120c0eed16b5c0d7936b18048b23  ./code/newex/fig_pde2d.png
1598  2e3275cfadaeb89decc7f6ad76742691  ./code/newex/fig_pde2d_data.json
2416  4f71d76d873201ac37862cc08015bb8a  ./code/newex/probe_timing.py
3466  58daf6281fd28ceb8921cb7a5b4afabc  ./code/newex/reproduce_baseline.py
33011  8c6a8e19681100e487dcc532079cf947  ./code/newex/results.json
2199  660ec18b6445731d267acfe46ec6710d  ./code/newex/run_campaign2d.py
741  755158927e48615370e6361aacd0b623  ./code/newex/runs/pde2d_L1-2_K256_mu0.5_s0.json
743  4617b3cbe9431e7a9bff6e928b4231ed  ./code/newex/runs/pde2d_L1-2_K256_mu0.5_s1.json
748  95087b98e25fbdfed61f381eca4c3c71  ./code/newex/runs/pde2d_L1-2_K256_mu0.5_s2.json
744  ed2bccdd6eb73531ee5ad36b4aafd824  ./code/newex/runs/pde2d_L1-2_K256_mu0.7_s0.json
748  db6729c440668f88f700d94439d4b6d6  ./code/newex/runs/pde2d_L1-2_K256_mu0.7_s1.json
749  4a091b354594cfa09bff95a34fe18ba6  ./code/newex/runs/pde2d_L1-2_K256_mu0.7_s2.json
744  d4dddad5a6b40e55ee0d538b23d40fa3  ./code/newex/runs/pde2d_L1_K256_mu0.5_s0.json
742  39e875abe25e787a34209e5e8c5a7beb  ./code/newex/runs/pde2d_L1_K256_mu0.5_s1.json
745  2a14e0806b4cdd8d9ee1f588536fd17f  ./code/newex/runs/pde2d_L1_K256_mu0.5_s2.json
744  2a3c8eae927e3c1a87d7087095dfa249  ./code/newex/runs/pde2d_L1_K256_mu0.7_s0.json
744  0feab57a0497dbdf391efad449ecce14  ./code/newex/runs/pde2d_L1_K256_mu0.7_s1.json
742  4b49b6d0abca8d1ea9f662a9ffc97090  ./code/newex/runs/pde2d_L1_K256_mu0.7_s2.json
738  76cfd041b24e7c470be7cba4ffa6392a  ./code/newex/runs/pde2d_L1_K48_mu0.5_s0.json
737  0068e3e9f9731a90eb3c8206224e0148  ./code/newex/runs/pde2d_L1_K48_mu0.5_s1.json
732  2e5662e5170c088a877bf541c35dc2a2  ./code/newex/runs/pde2d_L1_K48_mu0.5_s2.json
741  5b637bee17578f8f0aa62fa2a41ec93e  ./code/newex/runs/pde2d_L1_K48_mu0.7_s0.json
740  be3424863e80b5a8d6c890a424bf0c31  ./code/newex/runs/pde2d_L1_K48_mu0.7_s1.json
744  9bd9fd6a87ace23e9c7a13fff53c48c7  ./code/newex/runs/pde2d_L1_K48_mu0.7_s2.json
735  543f8c0bce28220d915ad67c68ed5ee0  ./code/newex/runs/pde2d_MLeg_K24_mu0.5_s0.json
736  3a41de4edb31d1b5b32ab7b184965153  ./code/newex/runs/pde2d_MLeg_K24_mu0.5_s1.json
739  5843c30e56d336c1cc8e5da93d39a93d  ./code/newex/runs/pde2d_MLeg_K24_mu0.5_s2.json
742  f7b5164100a17aa2fe8d12c28add94a4  ./code/newex/runs/pde2d_MLeg_K24_mu0.7_s0.json
742  2e21ddd9fe70fa973d7b79b1c21ce235  ./code/newex/runs/pde2d_MLeg_K24_mu0.7_s1.json
741  07dbf5fb8cb4a1a1718495d69edc193e  ./code/newex/runs/pde2d_MLeg_K24_mu0.7_s2.json
737  23e374bb42c1c70fe183b1f42a806441  ./code/newex/runs_pilot_nx16/pde2d_MLeg_K24_mu0.7_s0.json
4678  00fd789a323ba29874b6f928ad2d8e7a  ./code/newex/section_fragment.tex
9242  107272c18c12448ebc4717e301249c0b  ./code/newex/summarize2d.py
1229  c3626f790f0b1ae865441737776aff59  ./code/newex/tab_pde2d.tex
6990  2f0285148b06ce6562e2b58950277af2  ./code/newex/train_pde2d.py
1015  129107009df03198d2de5a6d7e9997eb  ./code/newex/verify_formulas.json
5142  25eaf7fea5141f5c82dd3e31b8703d31  ./code/newex/verify_formulas.py
2741  90f0e5a30d44d30e81c713b6d03daf1f  ./code/original_code/fractional_pinn_code/README.md
1261  35e5f47313b800c7b65c66b33d832f93  ./code/original_code/fractional_pinn_code/aggregate.py
5263  d9ebe373d2bc9af6b8987111bb0b7bce  ./code/original_code/fractional_pinn_code/campaign.py
2253  b927f16c8b15531661039755f8a26322  ./code/original_code/fractional_pinn_code/fracinv.py
4012  42ad37342ca76106eaa565170af8a5c2  ./code/original_code/fractional_pinn_code/fracpinn.py
9877  4d3c525fd861da3f9971280394a903be  ./code/original_code/fractional_pinn_code/fracpinn2.py
2155  e48c9745b88a64c9c5fb5a8dd6085f90  ./code/original_code/fractional_pinn_code/l12.py
2938  296feb10a13f2d058204b1990d8c992c  ./code/original_code/fractional_pinn_code/muntzleg.py
5974  142402706d6ff929a56681e81aca4a30  ./code/theory/EN_estimate.json
39853  61014e5ee9ca71adf265bd0beda1f88e  ./code/theory/THEORY_REPORT.md
681  d7e35e851fa33d74144755d2e4547f02  ./code/theory/analysis_summary.json
6312  305806b21221e56301c02f428d00d394  ./code/theory/analyze.py
23170  02b2d887b577087a7bddede46d09d6c7  ./code/theory/bernstein_EN.json
5614  2a39963e983f1d2b619191aeda14b51e  ./code/theory/bernstein_EN.py
2340  02eaa22b795e9653bb3754214a67b25d  ./code/theory/check_weights.json
2163  db8aa735ef9c9a26ebe808858777639a  ./code/theory/check_weights.py
2513  f4295106970be43e71b973c58c6e582a  ./code/theory/correct_crude.py
13222  a2520d2a94660fa287c36167fff4f7d4  ./code/theory/crude_bound_corrected.json
515  e4e199a06a12b23a05b6a168c5c50d56  ./code/theory/crude_bound_first24.json
4585  246dca29f089acbf7d4b6db5fdc8d057  ./code/theory/estimate_EN.py
23285  e3a681a54517e8ec8daff110bc44deb4  ./code/theory/fit_lambda.json
4513  fea04f91c9ddbb8765555977a15b1b8b  ./code/theory/fit_lambda.py
16648  d9317020fd35e0c1a5a67067697e69d7  ./code/theory/l2_signed.json
5202  948136a92b6d3be4baa189cf1580c5fd  ./code/theory/l2_signed.py
48437  e6b3fd6c0f0fd2281b395f0b25fa8f17  ./code/theory/lambda_N.json
1911  2b6dcfedafcc42d7f4fd75ce55f350eb  ./code/theory/recompute_crude_first24.py
22485  bf7ca2fef71108d1ecb5cb3d4e270415  ./code/theory/theorem_fragment.tex
3438  fc0a4f007ebac5833986579350babcb0  ./code/theory/verify_lambda.log
14154  416f050eabdefb7a3b00c90c9c07cdeb  ./code/theory/verify_lambda.py
3452  e1612e7ec47531ae40a4da6c0e5ee788  ./code/theory/verify_lambda_rerun_20261210.log
1158  f8b8c9f0b545a5067520c9300deceb0b  ./results/README.md
5424  8bc6fcef89e0b1654a5fdebec0b69846  ./tex/CONVERSION_NOTES.md
720954  3e95ea6588fa60f96efc8905ba10fb59  ./tex/fig_architecture.png
68310  b670120c0eed16b5c0d7936b18048b23  ./tex/fig_pde2d.png
383929  6c039056c4abe75ec5276c04231e181c  ./tex/fig_results_forward.png
1419158  8b5e164e2bdf3899a3583121d4ae2d71  ./tex/muntz_legendre_fpinn.pdf
66236  c133efcd1bf53e93b93014cfe4d01087  ./tex/muntz_legendre_fpinn.tex
792  cd166c28a7c8038f14dd5b57733b5d8f  ./tex/tab_ident.tex
2151  b42962636eeb1a365e482c2338c8265a  ./tex/tab_nodes.tex
1640  3685c2349e73e43a2b4047b02afe4cf5  ./tex/tab_ode.tex
1818  d145a892388e0ab170b57135dfc4f9f3  ./tex/tab_operator.tex
1221  3efddfcca806509e18df559b7513c2a8  ./tex/tab_pde.tex
1418  ec323489409a09c574db5acc527781e7  ./tex/tab_pde2d.tex
