# Reproduction of Section 6

```
pip install numpy scipy matplotlib pymupdf
mkdir -p data && cd data
curl -O https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/a9a
curl -O https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/w8a
mv a9a a9a.txt ; mv w8a w8a.txt ; cd ..

python3 verify.py       # analytic checks: jacobians, JVPs, finite-sum identities
python3 run_i1.py       # I1  cubic bilinear, the worst case      -> res_i1.json
python3 run_i3.py       # I3  planted sweep + dimension sweep     -> res_i3.json
python3 run_i2.py       # I2  a9a heterogeneity sweep + controls  -> res_i2.json
python3 run_a9a_add.py  # residual multisecant + directional error on a9a
python3 run_w8a.py      # I2  w8a (p = 600)                       -> res_w8a.json
python3 run_w8a2.py     # w8a: multisecant and the h = 1 block
python3 run_w8a_eg.py   # w8a: first-order baseline               -> res_w8a_eg.json
python3 run_rate.py     # asymptotic-rate study on I3             -> res_rate.json

# extended-horizon reruns of the two communication-free surrogates (round 3)
python3 run_long.py a9a 5341            # payload parity with extragradient  -> res_long.json
python3 run_long.py w8a 20000           # w8a, run to the tolerance          -> res_long.json
python3 run_sweep_long.py 30000 local 0.0,0.25,0.5 res_sw_a.json   # payload to tolerance
python3 run_sweep_long.py 30000 local 1.0,0.75     res_sw_b.json   #   over the 25 partitions
python3 run_sweep_long.py 30000 msec  0.0          res_sw_c.json
python3 check_gap.py    # dual gap at the NRes crossing            -> res_gap.json

python3 figs.py         # figures/*.pdf, figures/*.eps
python3 tables.py       # figures/tolerance_table.tex, figures/premise_table.tex
python3 fill.py         # section6_src.tex, appendixD_add.tex + results -> section6.tex, appendixD.tex
python3 splice.py       # replaces Section 6 and extends Appendix D, runs static checks
python3 preview.py      # modern-class review preview, page counts, undefined refs
```

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` when running several of the long
scripts at once: the operator evaluations are memory-bound and oversubscribing
BLAS threads costs a factor of five in wall-clock.

`core.py` holds VIJI (Agafonov et al., Algorithm 1), the inner extragradient
subsolver with the certificate, the surrogate constructions, the dual-gap
evaluation and the communication counters.  `problems.py` holds the three
instances.  No number in Section 6 is typed by hand: `fill.py` substitutes every
one of them from the result files and reports any placeholder left unresolved.

## What changed in this revision

* **Residual prior.**  The uncertified quasi-Newton baseline is the *projected
  least-norm multisecant* matrix `B = Pi_Gamma(Y S^+)` (`mode='msec'` in
  `core.viji`), computed by rank-revealing SVD.  `mode='damped'` (residual damped
  L-Broyden, Lemma 10) is still implemented and still run by `run_i2.py` and
  `run_a9a_add.py`, but as of round 3 it is not reported in Section 6: it is not
  a contribution of the paper and the point of 6.3 is made without it.
* **Dual gap.**  `core.dual_gap` evaluates `sup_u <F(z), z-u>` in closed form
  from the support function of Z.  For monotone F it upper bounds the Minty gap,
  so the compensated plot `Gap * T^{3/2}` verifies the rate theorems from above.
* **Rate study.**  `run_rate.py` uses a merely monotone variant of I3
  (`ev_lo = 0.05`); on a strongly monotone instance the observed decay is linear
  and an exponent measured there is uninformative.
* **Inner solver.**  `viji(..., inner_max, inner_cap, self_bisect, self_slack)`
  controls the inner budget; `model_delta='self'` sets the model level at the
  smallest value admitted by the certificate instead of the fixed envelope.
* **Operator fast path.**  `RobustLogistic._op` no longer materialises
  `U = A + r` (a dense `N x d` array per call).  The result is identical to
  `2.7e-15` and about five times faster, which is what makes the `w8a`
  first-order baseline affordable.

## Diagnostics used in the text but not needed to rebuild the figures

* `res_edir.json`, `res_edir_i3.json` -- realized directional Jacobian error;
* `res_forced.json` -- the first iteration at which the acceptance threshold
  falls into double-precision noise;
* `res_inner.json` -- the inner-certificate fraction as a function of `T`.

## Note on compiling the manuscript

The official `rcd-nd-eng` class fails on current TeX Live with
`Extra \endgroup` -- the journal template itself asks for TeX Live 2020
(Legacy) in Overleaf.  Page counts and cross-references were therefore checked
in a modern-class review preview that reproduces the journal text block
(`preview.py` in the delivery), which is also how `section6_preview.pdf` is
produced with all theorem numbers resolved.

## What changed in the latest revision of Section 6

* **Explicit surrogate formulas.**  Section 6.1 now displays $J_k$ for every
  method, eq. (37): the local Jacobian, the projected least-norm multisecant
  `Pi_Gamma(Y S^+)`, and the certified model `grad F_1 + B_k + C_{k,r}` with the
  learned columns `C_{k,r} = sum_l (H_k u_l) u_l^T`, `H_k u_l = e_l/||w_l||`,
  eq. (38) -- i.e. exactly what `core.multisecant` and the refinement loop in
  `core.viji` compute.
* **Damped L-Broyden** is no longer named as a foil in the Methods paragraph;
  it is used only in 6.3, where the two priors are compared.
* **Figure 2 legends** are outside the axes, one under each panel
  (`figs.py`); in panel (c) the two certified curves are now labelled by the
  model level `delta_k` they use, since they are the same method.
* **Truncated curves explained.**  6.2 states why Local-J and the residual
  multisecant occupy only the left part of Fig. 1 (2Mp per iteration, fixed
  45-iteration budget) and why Exact-J is the most expensive curve (Mp^2 per
  refresh).
* The independent analytic checks moved from 6.1 to Appendix D, where the same
  list already appeared (`splice.py`, first entry of `PATCHES`).


## What changed in round 3

* **The free surrogates are no longer stopped at the common outer budget.**
  At `T = 45` Local-J and the residual multisecant have transmitted `5.5e5`
  scalars, the leftmost 1% of the payload axis, and the old text read their
  position there as a stall.  They do not stall: they converge at the `O(1/T)`
  rate of Corollary 5, reaching `NRes <= 1e-3` on a9a at `h = 0` in 2525 and 5097
  outer iterations (`3.1e7` and `6.3e7` scalars, against `5.7e5` for the certified
  method), and on w8a in 8534 iterations (`2.6e8`).  `run_long.py` and
  `run_sweep_long.py` produce these runs; `core.viji` gained a `tol=` early stop.
* **Panel (b) of Figure 2 now measures cost, not attained accuracy**: the payload
  to reach `NRes <= 1e-3` against the measured similarity radius, over the same 25
  partitions.  Log-log slope `1.04` with `R^2 = 0.9999` for Local-J against a flat
  certified cloud, in place of the old fixed-budget regression (slope 0.79,
  `R^2 = 0.95`).  Filled markers are the four partitions censored at the 30 000
  iteration cap.
* **The tolerance is tied to the quantity the theorems bound.**  `check_gap.py`
  records the dual gap at each method's first iterate with `NRes <= 1e-3`; the
  range is `1.5e-6` (certified, which overshoot the threshold) to `1.7e-5`
  (Local-J).  The step `eta` of the natural residual is now stated in the text.
* **Diagnostics are no longer evaluated at every iteration.**  `viji(...,
  diag_stride=k)` evaluates `NRes(erg)`, `NRes(x_k)` and the dual gap every k-th
  iteration instead of every one; on the skipped iterations the previous value is
  carried forward and the record is flagged `diag=False`, so a tolerance crossing
  is still detected at a real evaluation and is located to within k iterations.
  Each of the three is a full pass over the data set: measured on a9a, an outer
  iteration of Local-J costs 26.2 ms with `diag_stride=1` and 15.6 ms with
  `diag_stride=20`, a factor 1.6, and the crossing moves from T = 2589 to
  T = 2601 (0.5%).  The default is 1 and **every number in the delivered Section 6
  was produced with `diag_stride=1`**; use the option for new long runs.
* **Damped L-Broyden removed from the text of Section 6** (see above); the
  placeholders `DAMPEND`, `EDIRDA`, `I3EDDA`, `I3EDRATIO` are gone from `fill.py`
  and `I3EDGAIN` (how much more accurate the multisecant prior is than the bare
  local Jacobian in the selected direction) replaces them.
* **Appendix D absorbs the diagnostics**: the heterogeneity recipe, the two
  controls on the server shard, the bandwidth factor across dimensions, the
  sharpness of the `q_k` bound and the double-precision limit of the directional
  test.  Written by `fill.py` into `appendixD.tex` and spliced by `splice.py`.
