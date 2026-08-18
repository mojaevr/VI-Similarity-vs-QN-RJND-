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
