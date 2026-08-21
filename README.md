# Reproduction of Section 6 and Appendix D

```
pip install numpy scipy matplotlib pymupdf
mkdir -p data && cd data
curl -O https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a
curl -O https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a
mv a9a a9a.txt ; mv w8a w8a.txt ; cd ..

python3 verify.py                 # analytic checks -> verify_out.json (quoted in Appendix D)

# --- runs.  Every script takes a shard specification and writes one file per
# --- shard; merge.py concatenates them.  Shards are independent processes.
python3 run_i2.py  sweep <h> <seed> shards/...     # a9a heterogeneity sweep, 25 blocks
python3 run_i2.py  control shards/...              # fixed-i.i.d.-server control
python3 run_i2.py  eg      shards/...              # tuned first-order baseline
python3 run_w8a.py sweep <h> <method> shards/...   # w8a, p = 600
python3 run_w8a.py eg      shards/...
python3 run_sweep_long.py 60000 <method> <h> <seed> shards/...   # free surrogates to the tolerance
python3 run_long.py <dataset> <h> <method> <cap> shards/...      # the same, with traces
python3 run_i1.py  <method> shards/...             # I1, the premise instance
python3 run_i3.py  sweep <beta> shards/...         # I3 similarity sweep
python3 run_i3.py  dim   <p>    shards/...         # I3 dimension sweep
python3 run_i3.py  bound <rho>  shards/...         # I3 sweep of L_1 for the JVP-budget bound
python3 run_rate.py <beta> shards/...              # asymptotic-rate study
python3 run_diag.py {edir,edir3,forced,inner,step,lam,acc,mult,mass,both,i1last,egplain}
python3 check_gap.py <method> shards/...           # the NRes tolerance read in the gap
python3 run_gaptol.py cell:<ds>:<h>:<seed> shards_gap/...  # Table 1 with the tolerance
python3 run_gaptol.py eg shards_gap/eg.json                #   stated in the gap itself

python3 merge.py 'shards/i2_*.json'    res_i2.json
python3 merge.py 'shards/w8a_h*.json'  res_w8a.json
python3 merge.py 'shards/i1_*.json'    res_i1.json
python3 merge.py 'shards/i3_b0*.json'  res_i3.json
python3 merge.py 'shards/i3_dim*.json' res_i3_dim.json
python3 merge.py 'shards/i3_bnd*.json' res_i3_bound.json
python3 merge.py 'shards/rate_*.json'  res_rate.json
python3 merge.py 'shards/gap_*.json'   res_gap.json
python3 merge.py 'shards/long_*.json'  res_long.json
python3 merge.py 'shards/sl_*.json'    res_sweeplong.json h,seed,method

python3 figs.py     # figures/{convergence,convergence_iter,mechanism_rate}.{pdf,eps}
python3 tables.py   # figures/{tolerance,dimension,accuracy,mult,both}_table.tex
python3 tables_gap.py  # figures/tolerance_table_gap.tex + the NRes/gap comparison
python3 fill.py     # section6_src.tex, appendixD_add.tex + results -> section6.tex, appendixD.tex
python3 checks.py   # asserts every claim of Section 6 / Appendix D that is a check
python3 install.py  # installs both into ../manuscript and runs the static checks
python3 preview.py  # modern-class build: LaTeX errors, undefined refs, page counts
```

Set `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1` when running several shards at
once: the operator evaluations are memory-bound and oversubscribing BLAS threads
costs a factor of five in wall-clock.

On macOS with NumPy 2.0 on Accelerate, every `matmul` raises spurious
`divide by zero` / `overflow` / `invalid value` RuntimeWarnings, including for
`numpy.ones((300,300)) @ numpy.ones((300,300))`.  They come from the BLAS
backend, not from the code, and the results are unaffected; run with
`PYTHONWARNINGS=ignore` if they get in the way.

## What is where

* `core.py` — VIJI (Agafonov et al., Algorithm 1), the inner extragradient
  subsolver with its certificate, the surrogate constructions, the closed-form
  dual gap and the communication counters.  It asserts the two accounting
  invariants at the end of every run: no full Jacobian in a certificate-based or
  communication-free mode, and `q_k <= p` everywhere.
* `naming.py` — one label and one (colour, marker, dash) style per method, used
  by both `figs.py` and `tables.py`.  A row of Table 1 and the curve reporting
  the same run therefore carry the same name by construction, and `checks.py`
  fails if they ever diverge.  No two methods share a colour and a marker,
  because Figure 2(a) spends the dash pattern on the heterogeneity level and has
  nothing else left to separate methods with.
* `problems.py` — the three instances.
* `run_diag.py lam` — the outer step of a free surrogate.  In (12) the parameter
  `beta_k` of a method declaring a uniform envelope is the constant `delta-bar`,
  so `lambda_k <= 1/(27 delta-bar)` however short the step has become, while a
  certified step carries `beta_k = (L1/2)||s_k|| -> 0` and its `lambda_k` is
  unbounded.  The accuracy of the surrogate enters neither that cap nor the
  factor-10 regularization of the inner model, which is why a local Jacobian
  within half a per cent of the global one still costs two orders of magnitude
  in iterations.
* `run_diag.py both` / `i1last` — the same runs read at the last iterate as well
  as at the ergodic output the theorems bound.  A surrogate with a declared level
  has its averaging weights capped at `1/(27 delta)`, so its ergodic average
  cannot forget the transient while its last iterate can: on `a9a` at `h = 0`
  Local-J is below the tolerance in the last iterate after 21 outer iterations
  against 2601 in the ergodic output.  On I1 the last iterate is the *worse* of
  the two and rescues nothing, which is what keeps the reading of that instance
  unchanged.  Neither measure is dropped, because only the first is what the
  theorems bound and only the second is what a run has in hand.
* `run_diag.py mass` — what the accuracy of a run is a function of.  Every
  method is dual averaging with the weights `lambda_k` of (12), so the quantity
  the analysis controls is `Lambda_T = sum lambda_k`, not `T`.  For a surrogate
  that declares a fixed level `Gap * Lambda_T` is flat along the whole run to
  within 1.1% on all four instances and agrees between the two such surrogates
  to within 6%, which fixes the iteration count as inversely proportional to the
  declared level and to nothing else about the surrogate.  It is *not* flat for
  Exact-J or the certified methods, whose `lambda_k` is unbounded, and it does
  not cover the first-order baseline; the appendix says so.
* `run_diag.py mult` — the one asymmetry of the protocol.  The baseline gets a
  fitted step, the second-order methods carry the constant 27 of (12).  This
  gives them the same freedom over a grid.  They gain 4.9x to 6.3x in payload,
  the certified method keeps a 74x lead over Exact-J, and the ordering between
  Exact-J and the baseline reverses -- which is why Section 6 states that
  ordering as a property of the asymmetry.  Past `m = 32` the trajectory no
  longer depends on the step at all: the outer iterate is pinned by the
  projection onto `Z`, so the tuned column is a limit and not a fit.
* `run_diag.py acc` — payload against the accuracy demanded, six tolerances.
  Table 1 is read at one of them, and the standing of the first-order baseline
  there is a statement about that tolerance: its payload grows like `1/eps`
  while a second-order payload is nearly flat in it.  The baseline is retuned
  over the whole step grid at every tolerance separately, so it is never charged
  for a step fitted at a different one.
* `constants.py` — every constant more than one run script needs: `L_1`, the
  checkpoint set of the measured similarity radius, the residual scale `eta`, the
  first-order step grid and the fit windows of the rate study.  They are computed
  once, cached in `consts_<name>.json` and imported, so a constant cannot differ
  between two runs that the text compares.
* `fill.py` — substitutes every number of Section 6 and Appendix D from the
  result files and fails if a placeholder is left unresolved.  No number in
  either is typed by hand.
* `checks.py` — re-derives from the result files every claim that is a check
  rather than a measurement, and verifies that the constants the runs used are
  the ones the text states.

## Conventions the text states

* The first-order baseline is reported at `gamma = 1/L_F`, the step it has a
  convergence guarantee for, so that it is held to the same standard as the
  second-order methods, whose outer step carries the constant 27 of the
  analysis.  `run_diag.py egplain` produces those runs, over the payload the
  panels of Figure 1 already span and no further.  The fitted-step runs are kept
  in `res_i2` / `res_w8a` and are quoted where the comparison turns on the
  baseline being strong: over `constants.EG_GRID` the winner is `c = 6` on `a9a`
  and `c = 8` on `w8a`, both past the range in which extragradient is guaranteed
  to converge; on I1 the winner is `c = 1` itself.
* On the LIBSVM instances `L_1` is a lower estimate obtained on a fixed probe
  set, not a certified bound.  An underestimate makes the acceptance test
  stricter and can only increase the reported product budgets.
* The outer step is `lam = 1/(27*(L1/2*|s_k| + beta_k))`.  For a step satisfying
  the directional condition the parameter `beta_k` admits two readings,
  `(L1/2)|s_k|` and `0`; the runs use the first, `core.viji(beta_rule='zero')`
  is the second, and `run_diag.py step` measures how much the reported factors
  depend on the choice.  Section 6 states the rule and Appendix D the
  sensitivity.
* `eta_nres` on I3 is `1/||A||_op`, which is neither `1/L_F` nor
  `1/sup||grad F||_op`; Appendix D states the value used on each instance and
  the two-sided bound that makes the choice immaterial.
* `load_libsvm` deliberately ignores the value after the colon, which is correct
  for the binary-feature sets `a9a` and `w8a` and wrong for anything else.
* The main instance is monotone and not strongly monotone, and `verify.py`
  checks both rather than asserting them.  `gamma = Rw^2/4` is the smallest value
  for which the `r` block of the symmetric part is positive semidefinite; with
  `lam = 0` the `w` block is `(1/n) sum_j c_j (a_j+r)(a_j+r)^T`, which inherits
  the rank deficiency of the design matrix (108 of 123 on `a9a`, 266 of 300 on
  `w8a`), so the kernel is there at every point of `Z` and `mu = 0` exactly.
* The two model levels of Section 6 are `bar-delta` and `delta_k^dir`, the
  latter being the fixed point of `delta = (L1/2)||x_delta - v_k||` capped by
  `bar-delta`.  `core.viji` records the level it handed to the inner model in
  `delta_mod` and whether the cap produced it in `delta_capped`, and
  `run_diag.py forced` aggregates both: on a capped iteration the two levels
  coincide and the two runs are the same method, which is what the reported
  separation between them has to survive.  The bisection is server-local --
  `inner_solve` touches no counter -- so it costs iterations, not communication.
* Table 1 can be read at either tolerance.  `NRes <= 1e-3` is the natural
  residual normalized by its value at `z_0`; `Gap <= 1e-3 * Gap(z_0)` is the
  closed-form dual gap, which is the quantity the rate theorems bound, with
  `Gap(z_0)` evaluated at the common starting point and therefore the same for
  every partition of a data set.  The trajectories are identical either way and
  only the iteration at which a run is cut differs, so `run_gaptol.py` re-runs
  the configurations of `run_i2.py` / `run_w8a.py` and stops them in the gap.
  The gap tolerance is reached far earlier by the communication-free surrogates,
  which is why the whole table is an order of magnitude cheaper to produce in it.
* Diagnostics (`NRes`, the gap, instrumented Jacobians) are counted separately in
  `Counter.nF_diag` and excluded from the communication accounts.

## Note on compiling the manuscript

The official `rcd-nd-eng` class fails on current TeX Live with `Extra \endgroup`;
the journal template itself asks for TeX Live 2020 (Legacy) in Overleaf.
`preview.py` rebuilds the body of the manuscript under `article` with the
journal's B5 text block, which is how LaTeX errors, cross-references and page
counts are checked here.
