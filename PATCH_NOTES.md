# Status of the open items

Every item that was open against Section 6 is closed.  What each needed and what
was done:

| # | Item | Resolution |
|---|------|------------|
| 1 | `tau_k` in the JVP-budget check | `core.py` records it; the whole I3 study was rerun, so the check uses the quantity Theorem 5 names on all 9 188 failing iterations. |
| 2 | gap cross-check incomplete | `check_gap.py` now runs all nine methods of Table 3; Section 6.1 reports the range over all of them. |
| 3 | I1 at a fixed horizon | The horizon is 600 outer iterations, ten times the old one.  The fixed-envelope variant no longer ends above its start; Section 6.3 explains why it stalls, in terms of `\bar\delta D^2`. |
| 4 | first-order step convention | The baseline is tuned: `gamma = c/L_F` over an eight-point grid, best of the grid reported, `checks.py` asserts the optimum.  The winner is far above the textbook `1/L_F`, which does not reach the tolerance at all. |
| 5 | constants mirrored by hand | `constants.py` computes them once, caches them and is imported by every run script; `checks.py` asserts that the constants recorded in the result files match it. |
| 6 | confidence intervals | The seed spread is reported per method family in the caption of Table 3 and per shard in Section 6.2; panel (b) of Figure 2 shows all 25 partitions individually. |
| 7 | missing seeds in the certified sweep | The sweep is complete: 25 partitions x 9 methods, asserted by `checks.py`. |
| 8 | the Frobenius bound is too loose to test | Appendix D now says so and explains why, from the failure condition itself, and reports what the data do confirm. |

Found and fixed while closing them:

* **The outer step rule was undocumented and moves the reported factors.**  The
  parameter `beta_k` of `lam = 1/(27*(L1/2*|s_k| + beta_k))` admits two readings
  for a step satisfying the directional condition.  Section 6.1 now states the
  rule, and Section 6.2 reports the sensitivity measured by `run_diag.py step`:
  the payload ratio between Exact-J and the certified method moves by 4.5% at
  the least biased shard and by 31% at the most biased one.
* **The four censored partitions** of the extended-horizon sweep are gone: the
  cap is 60 000 iterations and all 25 reach the tolerance, so the regression of
  panel (b) uses every point.
* **The cap on the outer weight** `lam_cap` never binds before the tolerance;
  `run_diag.py forced` measures this over 100 certified runs and `checks.py`
  asserts it.
* **The dimension sweep** is run to a common accuracy instead of a common
  horizon, so the payload ratio it reports is comparable with the rest.
