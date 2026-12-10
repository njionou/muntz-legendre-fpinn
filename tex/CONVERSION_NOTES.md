# Müntz–Legendre fPINN — v5: elsarticle conversion for JCP (10 December 2026)

Conversion of v4 (amsart, 19 p.) to Elsevier `elsarticle` (`[3p]`,
`\journal{Journal of Computational Physics}`) for submission to JCP.
Content is frozen: the body after `\end{frontmatter}` is identical to
v4 except for the Data and code availability sentence (below) and one
minimal reflow (below). Conversion script:
`~/workspace/paper-muntz-fpinn/convert_v5.py` (asserts the body diff).

## Structural changes

- Document class: `\documentclass[11pt]{amsart}` (+ `geometry`) →
  `\documentclass[3p]{elsarticle}`. Removed: `\todo` command
  definition (unused), `\date{Draft of \today}`, `\subjclass`,
  `\keywords`, `\maketitle`.
- Frontmatter (modelled on `~/workspace/lidstone-cd-kan/manuscript.tex`):
  `\begin{frontmatter}` with `\title`, `\author[aff1]{P.~Njionou
  Sadjang}` + `\ead{pnjionou@yahoo.fr}`, `\author[aff2]{H.~Donfack}`
  + `\ead{hubertdonfack@yahoo.fr}`,
  `\address[aff1]{University of Douala, National Higher Polytechnic
  School, Douala, Cameroon}`,
  `\address[aff2]{University of Douala, Douala, Cameroon}`, abstract
  verbatim from v4, `\begin{keyword}...\end{keyword}` with the v4
  keywords (`\sep`-separated) and
  `\MSC[2020]{65M70 \sep 65L60 \sep 26A33 \sep 33C47 \sep 68T07}`.
  No corresponding author is designated in the .tex (v4 names none);
  JCP's submission system will require one to be picked there.
- Theorems: the amsthm `\newtheorem` block (theorem/proposition/
  lemma/corollary/definition/remark, numbered by section) and the
  `proof` environment are kept verbatim, as in the Lidstone
  manuscript. Every statement, proof, label and `\ref` is unchanged.
- Bibliography: manual `thebibliography` kept verbatim (no BibTeX
  conversion). The now-unused `\bibliographystyle{amsplain}` line
  was removed.
- Packages: `algorithm,algpseudocode` kept (Algorithm 1 unchanged);
  `multirow`, `xcolor`, `mathtools`, `hyperref` kept.
- Float placement: the Lidstone manuscript's settings were added to
  the preamble (`\topfraction`/`\bottomfraction` 0.85,
  `\textfraction` 0.1, `\floatpagefraction` 0.6, `totalnumber` 5).
- Figure 2 (12-panel results figure, nearly square) was changed
  from `[t]` to `[p]`: in elsarticle 3p it is ~16 cm tall and could
  not fit on any page top alongside the tables, so it drifted to
  p. 18 and blocked Figure 3 to the last page. As a dedicated float
  page it now sits on p. 13, right after §6.3; Figure 3 is on p. 15,
  as in v4.

## Minimal reflow (content unchanged)

- Theorem 4.18, first line: `$\D\Lambda_N=\operatorname{span}\{...\}$`
  → `$\D\Lambda_N$ is the span of $t^{\nu_0},\dots,t^{\nu_{N'-1}}$`.
  This fixed the single new severe overfull (19.6 pt, run-in theorem
  head + unbreakable `\operatorname{span}`), the same rewording used
  for the §2.3 overfull in v3.

## Data and code availability — PLACEHOLDER, ACTION REQUIRED

The sentence now reads: "The Python code (operators, PINNs, L1 and
L1-2 baselines, campaign scripts) and the per-run results of all
trainings are publicly available in the public code repository at
**[PUBLIC DEPOSIT URL — to be inserted once the deposit is live]**."
No URL, DOI, repository name or platform was invented. Insert the
real deposit URL here before submission. (The verification bundle
`muntz-fpinn-v3-verification.zip`, 2.7 MB, is the natural content of
the deposit.)

## Compile results

- Toolchain (recovered 10/12/2026, see below): pdfTeX
  3.141592653-2.6-1.40.25 (TeX Live 2023/Debian); `elsarticle.cls`
  from `~/texmf/tex/latex/elsarticle/`; `algorithm.sty` required
  installing `texlive-science` (not in the base sets).
- `pdflatex` × 3 in `paper_v5/`: exit 0 each pass. **18 pages**
  (v4: 19 — one page saved because the floats no longer pile up at
  the end). 0 errors, 0 undefined references/citations, 0
  multiply-defined labels, **0 overfull boxes**. (Only harmless
  underfulls in the bibliography, as in v4.)
- Float placement (verified visually): Fig. 1 (architecture) p. 10,
  Fig. 2 p. 13, Fig. 3 p. 15; Table 1 (nodes) p. 5, Tables 2–3 p. 12,
  Tables 4–5 p. 13, Table 6 p. 15. Title page (p. 1) renders title,
  authors, affiliations, abstract, keywords, MSC and both e-mails
  correctly. Theorem 4.12 p. 6, Corollary 4.23 p. 9 read correctly.
  Nothing is cut off; all tables fit the text width.

## Toolchain recovery (10/12/2026)

`pdflatex` was missing after a VM replacement and
`/var/cache/apt/archives/` was empty (no cached .debs), so the
dpkg-from-cache route was unavailable. `sudo apt-get update` hung
~10 min on `mirror.cogentco.com`; killed it, temporarily removed
that mirror from `/etc/apt/sources.list.d/ubuntu.sources` (backup in
`/tmp/ubuntu.sources.bak`), update then took 8 s via
`azure.archive.ubuntu.com`. Installed
`texlive-latex-base texlive-latex-recommended texlive-latex-extra
texlive-fonts-recommended texlive-pictures lmodern
texlive-lang-french` (~3 min) plus `texlive-science` for
`algorithm.sty`/`algpseudocode.sty`. `updmap-sys` and format building
ran as part of the install; `mktexlsr ~/texmf` run for elsarticle.
The sources file was restored afterwards (cogentco mirror back in,
verified).

## Still open before submission

- Insert the public deposit URL (placeholder above).
- Pick the corresponding author in JCP's submission system (not
  designated in the .tex).
- Nothing has been submitted anywhere and nothing uploaded.
