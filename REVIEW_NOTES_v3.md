# Müntz–Legendre fPINN — v3 (10 December 2026)

Revision of v2 (18 p.) applying all 9 items of the independent review
`review_v2_for_muse.md`. Now **19 pages**, compiles with `pdflatex`
(3 passes): 0 errors, 0 undefined references, **0 overfull boxes**
(v2 had 2). The only remaining warning is the pre-existing harmless
amsart font warning (bold small caps in subsection headings).

## What changed, item by item

1. **Corollary 4.23 — must fix.** Rewritten as consistency evidence,
   using the reviewer's proposed text (with one precision: the
   products quoted, 1.3e-12 … 6.0e-14 at N = 24, are
   (1+Λ_N)·dist₂(u, DΛ_N), the D^μ distance being the larger one —
   verified against `l2_signed.json`). "Since dist₂ ≤ E_N on [0,1],
   this is only a necessary condition …, not a bound on it." The
   abstract and conclusion were checked: neither relied on the
   "one-sided" decay; both were still reworded under item 6.
2. **Remark 3.2 — spacing for μ = 1/√2.** The reviewer's correction
   is confirmed and applied: the exponents spanning Λ_24 have minimal
   spacing **0.121**; λ_24 = 5 (which defines L_24 and its zeros) lies
   0.050 from 7μ ≈ 4.950; both kept because integers are exempt, so
   the kept set can contain gaps below δ; the same gap occurs in Λ_N
   for every N ≥ 25. Verified from `lambda_N.json`: the stored list
   has 25 exponents (λ_0..λ_24); the first 24 have min spacing
   0.1213, all 25 have 0.0503. **Follow-up — δ in the crude bound:**
   Theorem 4.12 defines δ over the *spanning* exponents
   λ_0..λ_{N-1}, so the 10^56.1 in v2 used the wrong δ (0.0503).
   Recomputed with δ = 0.1213 (`work/theory/recompute_crude_first24.py`,
   output `crude_bound_first24.json`): **10^47.3**. The other four
   values reproduce exactly (10^46.0 / 10^41.3 / 10^50.6 / 10^42.8),
   which validates the recomputation. Remark 4.13 updated, and the
   overestimate range is now 10^35–10^44 (was 10^35–10^50).
3. **Theorem 4.12 / Lemma 4.10 — B = {0}.** Hypothesis added to both
   statements. The proof now uses ⌈μ⌉ instead of m, and adds the
   reviewer's fallback as a parenthetical: for B containing β < μ
   (e.g. β = 1/3 with μ = 0.5, the paper's own singular test) the same
   proof gives the bound with an extra factor t_1^{-(μ−β)}, t_1 the
   smallest node. Theorem 4.16 needs no new hypothesis: its solution
   class is B = {0} by definition, and it cites Lemma 4.10.
4. **Lemma 4.11 — μ ≥ 0.3.** Statement now begins "Let μ ≥ 0.3."
   (the Σ 2^{−μk} ≤ 6 step needs μ ≥ 0.263; the a = 2 check was
   already done for μ ≥ 0.3). Theorem 4.20 notes "(μ ≥ 0.3)" where
   K_μ is introduced.
5. **Notation m.** Summation index in the proof of Theorem 4.16
   renamed m → ℓ (including "Writing ℓ = K+1+s"); m = min(1, μ) kept
   in the statement and in Lemma 4.10. Proof of Theorem 4.12 uses
   ⌈μ⌉ explicitly (see item 3).
6. **Theorem 4.18 — title and abstract.** Retitled "L² distance
   formula; kept set" (it is an exact Parseval formula; the decay
   slopes are numerical fits, as the text already said). Abstract,
   Section 4 preamble and conclusion reworded to the reviewer's
   proposal: exact L² distance formula for the kept space, Jackson
   truncation rate for the full exponent set, Bernstein rate for the
   solution part; sup-norm rate for the kept space and growth bound
   on Λ_N remain open. Introduction item 2 needed no change (it
   claims an error bound, not a rate).
7. **Table 1 footnote — the 6.3×10⁻².** Verified in
   `code/graded/build_graded_operators.py` (line 104): it is
   max |(M V − W)_{ik}| over the rows t_i > 0, where V, W are the
   matrices of the orthonormal basis functions φ_j and their Caputo
   derivatives. Footnote and Remark 4.7 now say exactly that.
8. **2-D table ms/epoch.** Column kept, with a footnote in the
   caption: wall-clock times were measured on a shared two-core
   machine under varying load and are indicative only; the
   network-evaluation and flop ratios in the text are the reliable
   cost comparison.
9. **Typesetting.** Both overfulls fixed (3.4 pt: reworded §2
   sentence; 13.8 pt: the run-in subsection heading plus the
   unbreakable span{…} — reworded to "the span of
   t^{λ_0},…,t^{λ_{N-1}}"). Theorem 4.12 display (7) restructured:
   Λ_N ≤ ‖V⁻¹‖_∞ (λ_max+1)^μ S_N with S_N defined below the display.
   Font warning: **tried** `\usepackage[T1]{fontenc}` + `lmodern` —
   it did not remove the warning (Latin Modern has no bold small
   caps either) and it cost a page (19 p.) plus a worse overfull
   (19.1 pt), so it was reverted. The warning is harmless and stays.

## Verification

- `pdflatex` × 3 in `paper_v3/`: exit 0 each pass, 19 pages,
  0 errors, 0 undefined references/citations, 0 overfull boxes,
  0 multiply-defined labels.
- Crude-bound recomputation reproduces the four unchanged values
  exactly and gives 10^47.3 for μ = 1/√2 (script + JSON in
  `work/theory/`).
- Key rewritten pages read back in the PDF (abstract, §4 preamble,
  Theorem 4.12 p. 6, Corollary 4.23 p. 9).

## Still open (unchanged from v2)

Author items: affiliations, e-mails, MSC 2020, funding, public
code/data repository, Borwein–Erdélyi–Zhang last page, final title
and authors of the in-preparation fractional discrete reference,
target journal. Scientific: sharp bound on Λ_N, proved joint
sup-norm rate for the kept space, proof of ‖V⁻¹‖_∞ = 1.
