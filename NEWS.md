# jaba.rtmb 0.9.3 (development)

## New

- `jaba()` builds a Bayesian model by default (`bayes = TRUE`; it was `FALSE`). `method = "ml"`, `jaba_ml()` and `jaba_vi()`
  give the same results as before: they build the model without the priors of the outer parameters. Only code that
  uses the objective of `jaba(model, data)` directly has to say `bayes = FALSE` for the likelihood.
- `jaba(method = "map")` gives the posterior mode of the outer parameters, with the latent variables integrated out.
- `logLik()`, `AIC()` and `BIC()` work for fits with priors: `method = "map"`, `"bayes"` and `jaba_mcmc()` results. The
  value is the log-likelihood at the posterior mode without the priors (`?"jaba-logLik"`). They used to stop.
- `smooth_curve(fit, basis)` gives a smooth curve with its band from a `method = "map"` or `"ml"` fit. `smooth_basis()`
  and `smooth_curve()` are re-exported from jaba.ir; `?smooth_basis` shows how to write the model.
- `fitted()`, `residuals()` and `predict()` work on ML and MAP fits (they stopped with "not implemented"). The value is
  the mean of each observed variable at the estimates, with the latent variables at their conditional modes or posterior
  means, or at the mean of their distribution (`latent = "population"`). `predict()` takes `newdata` and
  `type = "prob"` for categories; `residuals()` has `"response"` and `"pearson"`. The tests compare them with `lm()`,
  `lme4::glmer()` and `MASS::polr()`.
- `jaba_mermaid()`, `jaba_dot()`, `jaba_plot_graph()` and `plot()` on a model draw the model graph (jaba.ir 0.6.0: DAG,
  moral graph, inference plan). The structure report of a model (class `jaba_structure`) also has the nested tree, the
  predictors, the B matrix of a linear Gaussian block and the number of shared subexpressions. These are reported, not
  yet used by the engine.
- `method = "variational"` is accepted as another name for `"vi"`, and `|> variational()` for `|> vi()`.
- `jaba_elgm(control = list(backend = "anvl", laplace_is = 400))` works. RTMB computes the correction, anvl the rest.

## Wrong results fixed

- Bounds. `method = "map"` and the samplers ignored the bounds of most priors: `normal(0, 1, lower = -0.2)` could give
  -0.96. Scalar bounds, vector bounds (one per element) and bounds computed from the data are now kept, for every
  distribution that takes `lower` and `upper`. `jaba(lower = , upper = )` can narrow the range of a prior but not widen
  it. Starting values outside the range are moved inside.
- `fix()`. A value fixed on a bound of its prior was replaced by a value inside the range; it is now kept. A value outside the
  range stops, with the element, the value and the range. A value whose log or logit is infinite, such as a slope
  fixed at 0 under a lognormal prior, stops too. A `beta()` parameter fixed at 0 or 1 and a standard deviation fixed at 0
  are named; the messages asked for other `inits`.
- Truncation. The constant is computed on the log scale, so it stays finite far in the tail. In BUGS code, `T()` on
  `dlogis()`, `dweib()` and `dshash()` has it too. Censored rows of a truncated outcome divide by it as well. An outcome
  truncated at a data vector (`y ~ normal(mu, s, lower = cens, observed = TRUE)`) can be fitted.
- `ordered()` is enforced. It was ignored, so the estimates could be in another order. A fit that ends on the edge, with
  two equal values, stops.
- Several `enumerate()` variables. Only the first was summed out, and the others stayed at their starting values. A DINA
  model with two attributes written as two variables gave -235.81 where the right log-likelihood is -231.39. The sum
  now runs over all combinations of the classes, also when the prior of one class depends on another
  (`z2 ~ categorical(A[z1, ])`). `post_class()` has one named column for each combination. Variables with different units
  (persons and items) stop, and the message recommends `cond_gibbs()`.
- Two peaks. Models in which `theta` has a distribution with two peaks given the data (`theta^2`, `abs(theta)`, unfolding
  models) move from points around one peak to a fixed grid, with a message. The log-likelihood was off by 0.1 to 0.7. With
  several latent variables per person, or a Laplace layer, there is a warning.
- Steep curves. After a fit with `quadrature()` and one latent variable per person, the integral is compared with a fine grid at
  the estimate. When they differ by more than 0.02 (0.0002 per person with many persons, at most 0.5), the model is refitted on
  a fixed grid, with a message. `1.5 * tanh(3 * theta)` with 500 persons was off by 12.7 and `2 * plogis(12 * theta)`
  with 30 persons by 1.1. When the grid is not stable either, and with two latent variables per person, a warning gives the size of the error.
  The check no longer stops when only the denser of its grids sees two peaks: `2 * plogis(20 * (theta - 0.6))` gave
  -110.88 without a message where the integral is -110.55.
- `grid()` with too few nodes for a steep curve. The same comparison now runs for `grid()` with one or two latent variables
  per person, and a warning gives the size of the error. The nodes are yours, so the model is not refitted.
- Bends. `max()`, `min()`, `pmax()`, `pmin()` and `abs()` of a parameter or a latent variable work, also inside your own
  functions; `max(0, x - k)`, `pmax()` and `pmin()` used to stop. Change points (`max(x - k, 0)`) give the log-likelihood of the
  integral by hand. A bend in the latent variable (`min(theta, b)`) goes through the same comparison with a fine grid; it was off by 0.10 without
  a message. Where the comparison is not possible (a Laplace layer with several effects, `quadrature()` on top of one, many
  latent variables per person), there is a warning. An estimate that ends exactly on a bend has no standard error (`NA`, with a warning).
- A slope that runs to infinity under `method = "ml"`. The log-likelihood of a 2PL with 400 persons and 12 items was reported 9.6
  too low. The same check repairs it, and a warning names the parameters.
- `step()`, `sign()`, `floor()`, `ceiling()`, `trunc()`, `round()`, `signif()`, `as.integer()`, `%%` and `%/%` of
  a parameter or a latent variable stop, like `ifelse()` does, also inside your own functions. Some gave wrong
  numbers: `step(theta[person] - b[item])` gave -121.84 (right: -121.50), and `as.integer(theta[person])` -116.48 (right: -111.62).
  They still work on data and on classes.
- `nobs()`, which `BIC()` uses, counts only units with data, adds the observed rows that depend on no latent variable,
  and counts a censored row once. When a shared effect connects all data (random items), it is the number of persons.
  It was 1, so BIC had no penalty.
- `jaba_mhrm()` reports the log-likelihood, AIC and BIC without the priors. `jaba_blrt()` stops for fits with priors.
- For outcomes on a large raw scale (parameters above 1000), the optimizer rescales the parameters and runs again. It
  could stop before the mode and report convergence.
- Quantile regression (`asymmetric_laplace()`) and Laplace errors (`double_exponential()`) reach the exact solution.
  `nlminb()` stopped near the minimum with "false convergence" because the objective has kinks; a BFGS method for
  nonsmooth functions now takes over. Against `quantreg::rq()` on ten fits (engel, stackloss, simulated data with six
  predictors) the largest relative difference in a coefficient is 7.7e-11. It was 0.0065 in the old test case.
- Those models have no standard errors any more. The Hessian misses the kinks; with priors in the objective it
  silently returned the prior SD. `summary()` and `vcov()` give `NA`, and `summary()` says why.
- A mixture that stops at the one-class solution from the default starting values, or at one where some of the classes
  have the same parameters, is refitted from four random starting points, with a message (`"ml"` and `"map"`). In 16
  simulated data sets, 13 stopped there before (-logLik 38 to 320 too high); all 16 now reach the best of eight starts.
  Starting values given by the user are kept, with a warning. Classes that the model cannot tell apart by design, as with
  some Q matrices of a DINA model, are not reported.

## Crashes fixed

- `grid(nodes = 21)` and `grid(nodes = 0)` ended R with a segmentation fault. `nodes` are the positions, not their number; anything
  but two or more increasing numbers stops, and the message says what to write.
- `ifelse()`, `max()` and `prod()` on classes with a `bernoulli()` prior, as in DINA and DINO models written with
  `ifelse(eta == 1, 1 - s[item], g[item])`, stopped with "lost class attribute".
- `logLik()`, `AIC()` and `BIC()` stopped with "the priors are not finite at the estimate" for models with `theta^2`.
- `fitted()` and `predict()` work when the model uses your own function; they did not find it.
- A data column named `pars` works.
- The `shash()` distribution works with RTMB 3.0, which no longer exports the density that it used.

## Warnings and messages

- `laplace()` with little data for each element is not accurate. With one latent variable per unit, the integral at the estimate is
  compared with a fine grid, and a warning gives the size of the error when it is above 0.1 (0.001 per unit with many
  units, at most 1). It recommends `quadrature()`.
- `laplace()` on a curve with a bend or two peaks (`sqrt(theta^2)`, `theta^2`) stops with that reason. It asked for other
  starting values. `laplace()` together with classes stops and says to write `|> quadrature()`.
- Advice names what you can write: `quadrature(points = )` and `grid(nodes = )`, not `sr_adaptive`, `sr_grid` or `sr`.
- A model that RTMB cannot record stops with the functions to check. The generated code is printed only with
  `options(jaba.rtmb.show_code = TRUE)`.
- A guarded `log()` or `sqrt()` of the data, `ifelse(x > 0, log(x), 0)`, gives no "NaNs produced" warnings.
- A bound that depends on an estimated parameter, a data value outside its range, and a range without any value stop with
  the names. A latent variable with a range (`uniform()`, `exponential()`, `lower =`) stops, and the message gives the
  formula to write instead. `theta ~ exponential(1)` with `quadrature()` gave -111.01 where the right value is -110.56.
- `jaba()` says so when an observed variable has `NA`: one line with the count. Missing outcomes are left out
  of the likelihood, as before; there used to be no message. Missing values that other statements read (a modeled
  covariate) are unknowns of the model: they are integrated out, not left out.
- `jaba_mcmc()` warns about short chains only when they are short: about 100 effective draws per chain or fewer, and it
  says how many there are. It used to warn whenever the batch-means error had not levelled off, which happened in every
  one of 500 runs of a 2PL whose MCSE was fine. When the error has not levelled off, the reported MCSE is now
  extrapolated, which removes most of its downward bias.
- A model that is not identified is now caught more often. The ridge check of `summary()` and `vcov()` runs when the
  smallest eigenvalue of the scaled Hessian is below 1e-3 (it was 1e-4, on the correlation matrix of the estimates).
  A 2PL with free slopes and a free standard deviation of the latent variable (N = 300, J = 5) gave 1e-8 to 8e-4
  over 15 seeds and used to pass with convergence 0, finite SEs and no warning in most of them; all 15 are now
  reported, with `NA` for the SEs on the ridge. Identified 2PL fits give 0.05 to 0.2 and are not affected.
- `summary(fit, scale = "original")` no longer gives z and p for the variances on the diagonal of a covariance
  matrix (`Sigma[1, 1]`): 0 is on the boundary, where the Wald test does not hold. Covariances keep them.
- `blavaan2bugs()` says that it needs the runjags package. Without runjags, blavaan writes no JAGS code.

## Documentation

- `?jaba`, `?jaba_ml`, `?jaba_elgm` and `?jaba_mcmc` have examples.
- `?jaba_elgm` says that the interval of a standard deviation near zero is too narrow, with the coverage found by
  simulation-based calibration (`bench/sbc`). The same study found no miscalibration in `jaba_mcmc(method = "mh")`.
- Two vignettes. `quickstart` fits the common models. `validation` compares 14 fits with `lm()`, lme4, glmmTMB, ordinal,
  MASS, lavaan, mirt, quantreg and poLCA; every number is computed when the vignette is built, and a second table
  tests the explanation of each difference.
- The tutorials and `inst/examples` run again: observed statements have `observed = TRUE`, and the G-DINA tutorial
  uses `plogis()`.

## Name

- The package is renamed from jaba to jaba.rtmb. Load it with `library(jaba.rtmb)`. The functions and the
  classes keep their names (`jaba()`, `jaba_fit`). Messages start with `jaba.rtmb:`, and the options are
  `jaba.rtmb.quad_tape`, `jaba.rtmb.inner_rule`, `jaba.rtmb.sparse_rule`, `jaba.rtmb.vi_tape` and so on
  (they were `jaba.quad_tape`, ...). The name jaba goes to the package that was called jaba.cond.

# jaba 0.9.2

- Requires jaba.ir 0.3.1, which finds jaba's distribution registry and density and function tables again (registered
  distributions, the log density of a row in `jaba_gibbs()` and `jaba_simulate()` checks), and no longer reads a data
  covariate of length N as the K class logits of `categorical(logit = )`.
- Marginalizing a Markov chain of classes (`z[i, t] ~ dcat(A[z[i, t - 1], ])` with `|> enumerate()`) stops with a
  clear message: the RTMB engine sums one declaration's classes at a time and has no forward algorithm. It used to
  fail with an internal error.
- Documentation: `jaba_rotate(target = )`, `jaba_lca(cores = )` and the newer `jaba_mhrm()` arguments are documented
  (`R CMD check` warned); `jaba_blrt()` and `jaba_lca_summary()` get their own help pages.
- `mixture()` with three or more components works: jaba.ir writes it as `log_mix_k(w[1:K], ...)`, which jaba's
  function table did not have ("could not find function"). The log likelihood equals the closed form and jaba.torch.
- Tests use the strict syntax of jaba.ir (`observed = TRUE` on data statements, `plogis()`, `|> quadrature()`,
  `|> ordered()` on cutpoints) and the jaba.torch 0.5.0 API.

# jaba 0.7.0

## BUGS code moves to jabaBugs

- `jaba()` takes only models from `jaba_model()`. BUGS code (`quote({ ... })`,
  JAGS or WinBUGS text, files) stops with a message that points to the
  separate package jabaBugs (https://github.com/jiewenTsai/jabaBugs). The
  same holds for the one-step forms `jaba_ml(code, data)`, `jaba_elgm()`,
  `jaba_mcmc()` and `jaba_vi()`.
- The signature of `jaba()` is now `jaba(code, data, inits, lower, upper,
  bayes, silent, method, ...)`. The arguments that only BUGS code needed
  (`constants`, `fixed`, `random`, `sr`, `marginalize`, `pd_par`, `log_par`,
  `sr_grid`, `integrate`, `map`, `dcat_sum_one`, `sr_adaptive`, `latent`)
  are gone: in `jaba_model()` a pipe chooses the integration
  (`|> quadrature()`, `|> grid()`, `|> laplace()`, `|> enumerate()`),
  `|> fix()` fixes values, and sizes and constants go in `data`. Passing one
  of them stops with a message saying so.
- `blavaan2bugs()`, `blavaan_estimates()` and `blavaan_posterior()` are no
  longer exported, and `cut()` inside BUGS code is no longer reachable from
  `jaba()`. The BUGS reader stays inside the package: the tests and the
  golden values use it through an internal option.
- `inst/examples/` is rewritten in the embedded syntax; the three blavaan
  examples are removed. `tutorials/compare-birt` drops the section that fitted
  birt's JAGS code, and `tutorials/compare-mixtures` no longer fits the
  analytic growth mixture, which needs a covariance matrix built from scalar
  parameters (not yet possible in `jaba_model()`).

## Optional anvl backend

- `jaba_ml(model, control = list(backend = "anvl"))` computes the core of the
  structured Laplace layer (the Louis Hessian and the adjoint gradient) with
  anvl, which compiles it with XLA. RTMB stays the default. The inner Newton
  solve, its damping and the recentring are the same code for both backends.
- anvl is in Suggests only and is never loaded with jaba.
  `jaba_install_anvl()` installs pjrt, stablehlo and anvl from GitHub and
  downloads the PJRT CPU plugin. Without them, `backend = "anvl"` stops and
  names this function.
- Coverage for now: one quadrature variable, identity transforms, and the
  densities dnorm, dbern_logit, dtppcm_cols, dpcm_cols and dcatlogit_cols.
  Other models stop with a message that lists what is supported.
- TPPCM, random items: at N 2000 x J 20 a fit with summary took 124 s with
  anvl against 924 s with RTMB (the RTMB time is from an earlier run on the
  same machine, not rerun), with the same -logLik. At N 400 x J 10 it was
  33 s against 58 s, of which about 21 s is compiling. The compiled programs
  are kept for the session, so a second fit of the same model does not
  compile again.

## Modular estimation and the embedded syntax

- `jaba_model()` is exported: the embedded syntax is the main interface.
- `b ~ normal(...) |> cut()` marks parameters fixed by the measurement module.
  jaba fits that module first, moves its estimates into the data and fits the
  rest. Standard errors: `cut(se = "auto")` (default: `"sandwich"` with 100 or
  more independent units, `"md"` with 20 to 99 unless a unit's leverage is
  above 0.75, otherwise `"corrected"`), `"corrected"` (two-step correction
  after Murphy and Topel 1985), `"naive"`, `"sandwich"` (stacked M-estimator)
  and `"md"` (Mancl and DeRouen 2001 bias correction). `method = "bayes"` gives
  the cut posterior. `cut(feedback = TRUE)` prints how far the full model moves
  the shared parameters.
- New `jaba_pbmi()`: posterior bootstrap for the cut model.
- A variable given partly in `data` (NA for the rest) is integrated over
  its missing elements only when those elements feed the data directly (a
  missing covariate, theta known for a few persons). An outer vector such as
  `mu_b`, whose elements feed other unknowns, now gets the layer it would get
  with no data at all. Before, it was integrated on a fixed grid, which
  changed the model.
- Variables that jaba moves into the quadrature layer by itself use
  adaptive quadrature even when no `|> quadrature()` is written. Before,
  they fell to the fixed grid `SR(-7, 7, 0.2)`.
- `|> quadrature()` and the other pipes work on a variable given partly in
  `data` and act on its missing elements. On a variable with no NA they
  still stop.

## Three-layer models with a dense Laplace layer

- When item parameters sit in the Laplace layer next to adaptive quadrature
  over theta (TPPCM with random item parameters), the Laplace block is dense
  once theta is integrated out. A new structured Laplace layer (Louis'
  identity for the Hessian, adjoint gradient) handles this case without
  TMB's sparse Hessian tape. `control = list(laplace_engine = "auto")` picks
  it when the block is dense and has at least 20 elements. Use
  `"tmb"` or `"louis"` to choose. `louis_max_block` (default 12) bounds the
  block size. The value and gradient equal TMB's to rounding. TPPCM, 400
  persons and 10 items: `jaba_ml()` 198 s against 961 s with the same
  estimate. 1000 persons and 30 items: gradient 2.6 s against 83 s.
  `print()` names the engine. `jaba_elgm()` re-centres the quadrature at each
  outer node without retaping. `jaba_mcmc(method = "stan")` keeps TMB.
- Without `start`, `jaba_ml()` with the structured Laplace layer first fits
  the hyperparameters with the Laplace-layer mode held at its start value
  (the second step of a two-step fit) and keeps that start when it lowers the
  objective. The inner solver starts from a first-order prediction of the
  mode (implicit function theorem). TPPCM 400 x 10 with random item
  parameters: 339 s to 275 s, same estimate.
- The inner Newton of the structured Laplace layer damps each direction by
  its own diagonal (Marquardt scaling) and falls back to the common scale
  only when that fails. With an outer SD at its lower bound, the common scale
  had damped every other direction about 1e8 times too much: TPPCM 2000 x 20
  at `sigma_b = 1e-8`, 200 steps and failure before, 13 steps now.
- With the structured Laplace layer, the adaptive grid of each person is now
  centred and scaled at the posterior mean and SD of theta given the
  Laplace-layer mode (Naylor-Smith moment centring), not at the joint mode
  of the Laplace layer and theta. The joint mode inflated the item slopes
  (about 1.5 times in TPPCM 400 x 10), so the grids were about 30% too
  narrow and 10 points per person were not enough. The object is built once
  per number of points; each round only moves the grid. Early outer steps
  move the grid every 3 steps. The inner solver stops at once when it stalls
  at the floating-point limit (a variance tried at its lower bound took
  20 s per evaluation). TPPCM 400 x 10: 275 s to 61 s, -logLik 4827.7883 to
  4827.7851 (40 points per person: 4827.7851), no refit with 20 points.
- `dpcm()`, `dtppcm()` and `dcatlogit()` sum over categories by a
  log-sum-exp shifted by the mean logit instead of `RTMB::logspace_add()`,
  whose higher derivatives are costly on the tape. Values and gradients are
  the same to 1e-15. TPPCM 400 x 10: one value and gradient 0.78 s to
  0.48 s, `jaba_ml()` 67.6 s to 43.1 s (quiet machine, one core). A row
  whose logits span more than about 900 would overflow; a non-finite or
  single logit falls back to `logspace_add()`.
- `jaba_elgm()` and the other Bayesian fits now use the structured Laplace
  layer too (the automatic choice skipped it for models built with priors),
  and each outer node re-centres at the posterior moments. TPPCM 400 x 10,
  `k = 3`: it used to stop with an error after the TMB objective became NaN
  (peak memory 11.9 GB); it now finishes in 759 s with 1.6 GB, and the node
  values are within 4e-5 of 40 points per person.
- Otherwise, a dense Laplace layer now uses TMB's compressed Hessian tape
  (TPPCM 500 x 10: peak memory 8.8 GB to 2.5 GB).

## Quadrature

- `|> quadrature()` is always adaptive. Without points: 10 per dimension up
  to 3 dimensions, 7 for 4, 4 from 5 on.
- `jaba_ml()` checks the number of quadrature points by how many joint SEs
  the estimate would move with more points, and redoes a one-dimensional fit
  with twice the points when the shift exceeds 0.1 SE.
- When the adaptive rounds diverge (an estimate running to infinity),
  `jaba_ml()` names the parameters, refits on the fixed grid and returns
  the better fit with a warning.
- A warning when the fixed sr grid is too coarse for the posterior SD of
  the latent variables (Bilodeau, Stringer and Tang 2026).
- `options(jaba.inner_rule = "stroud7")`: degree-7 spherical rule for units
  of 3 to 6 dimensions (opt-in).
- Nested quadrature for three-level models in `jaba_casewise()` and
  `weights =`, with posterior moments.

## ELGM

- The outer grid depends on the number of outer parameters: product k = 5
  up to 3, product k = 3 up to 6, a sparse grid beyond (nested
  Genz-Keister rule).
- New checks in `$checks` and `print()`: tail probe along each parameter
  (`tail_ratio`), sensitivity of the grid to the parameter order, grid minus
  importance-sampling estimate in IS standard errors, Newton decrement at
  the mode, and the classification of a Hessian that is not positive
  definite (saddle, flat or noise).
- `quantiles = "marginal"` uses re-adapted marginals, and quantiles come
  from a CDF that ends at 1.
- New `jaba_elgm(control = list(laplace_is = 400))`: corrects the Laplace
  layer by importance sampling (draws from its Gaussian, shifted block by
  block), at the mode and one SD either side along each outer parameter, and
  adds the fitted quadratic to the log posterior at every grid point. Needs
  the structured Laplace layer; off by default. With 1000 persons and 30
  random item parameters the bias of the mean of log sigma_a falls from 0.18
  to 0.04-0.05 posterior SDs (three seeds; reference by MCMC).

## Convergence and inference

- The Newton decrement (distance to the optimum in joint SEs) is the
  common stopping rule. A fit that `nlminb()` does not report as converged
  is accepted when it is within 0.001 joint SEs, after up to three Newton
  steps.
- One last Newton step with the Hessian already at hand. `jaba_elgm()`
  takes it at the outer mode every time. `jaba_ml()` takes it when
  `nlminb()` does not report convergence. The step is kept when the Newton
  decrement falls, not when the objective falls, because on a flat
  objective the change in the objective is at rounding level. Small 2PL
  ELGM: decrement 2.45e-5 to 2.27e-10. `$checks$newton_decrement` reports
  the decrement after the step.
- `summary()` flags parameters whose Wald interval is too narrow
  (`attr(, "wald_ratio")`).
- `jaba_casewise()` adds the Kass and Steffey (1989) term
  (`post_sd_total`, `outer_share`) and latent moment checks. Scores are
  computed by two reverse passes (2PL, 1000 persons: 28.5 s to 6.3 s).
- MCMC: Monte Carlo SEs by binned batch means, log-posterior checks, and
  spread starting values for `jaba_stan()`.

## Speed and robustness

- `vcov()` and `summary()` no longer build an AD Hessian over grid sums of
  3 or more dimensions (it ran out of memory), and probe log-scale edges
  only where the curvature allows one (2PL: 15 s to 0.1 s).
- Per-unit scores and the Kass-Steffey term (`jaba_casewise()`, `jaba_ipcr()`,
  `cut(se = "sandwich")`) use a sparse Jacobian: each unit's output is swept
  over its own part of the tape only. MNLFA with 1000 persons and 60
  parameters: `jaba_casewise()` 10.7 s to 5.0 s, same values to 1e-13.
- TMB internals are reached only through accessors, and the functions
  that evaluate the objective at many points restore TMB's state on exit.
- The structured Laplace layer no longer keeps its tapes after the fit is
  removed. The readers passed to `RTMB::DataEval()` could reach the tapes
  through their environment, a cycle that R's garbage collector cannot
  break, so every object built in a session stayed in memory (TPPCM
  400 x 10: 0.55 GB more per object; now flat over five build-and-drop
  cycles). This mattered most in simulations that fit many data sets in
  one R process.
- When TMB fails while building the sparse Hessian of a Laplace layer (for
  example out of memory), the objective quietly becomes `NaN` and RTMB's
  tape is left recording, so later matrix assignments in the session turn
  into AD values. `jaba_ml()` and the other fits now stop with an error that
  says so and suggests `laplace_engine = "louis"`, instead of failing later
  with an unrelated message.
- Generated quantities no longer enter the objective. A Markov chain of
  classes is refused with the reason.

# jaba 0.6.1 (2026-12-05)

- `jaba_ml()` and the other ML fits were slower in 0.6.0: the rerun of `nlminb()` with
  `scale = sqrt|diag H|` (added for badly scaled parameters) was triggered by the message of the
  refinement pass, which at `rel.tol = 1e-14` usually ends in false or singular convergence. It then
  spent 2p gradient evaluations on the Hessian diagonal without changing the estimates (IMPS MGRM,
  161 parameters: 12.0 s instead of 3.7 s). The rerun now depends on the first pass only, as intended.
  Estimates are unchanged (IMPS MGRM: identical; a 2-D latent test model: parameters within 4e-5,
  logLik within 6e-8).
- The BUGS line with nimble parsing continues as the separate package jabaBugs
  (<https://github.com/jiewenTsai/jabaBugs>; jaba 0.4.2 renamed, branch `exp-0.5` = jaba 0.5.0).

# jaba 0.6.0 (2026-12-05)

## jaba's own IR

- IR fields are `lhs`, `rhs` and `dist` (were nimble's `targetExpr`,
  `valueExpr`, `distributionName`).
- Multivariate distributions take the matrix itself:
  - `dmnorm(mean, cov)`: `prec = Q` becomes `cov = inverse(Q)`, and
    `cholesky = U, prec_param =` becomes `t(U) %*% U` (inverted for a
    precision). The density is `RTMB::dmvnorm()`.
  - `dwish(df, scale)` and `dinvwish(df, scale)`: the BUGS `R` form becomes
    `scale = inverse(R)`.
  - The `lifted_chol_*` declarations and their substitution in the generator
    are gone. A matrix argument no longer has to be written with its ranges.
  - New test: the three densities against their definitions.
- The embedded syntax (`jaba_model()`) writes its statements in the IR's
  standard form, with named standard parameters (`dnorm(mean =, sd =)`,
  `dgamma(shape =, scale = 1 / beta)`, `dwish(df =, scale =)`). The BUGS
  conventions (positional precision and rate, the `R =` and `S =` matrices)
  are now read only from BUGS code. The internal translator
  `dsl_to_bugs()` is renamed `dsl_translate()`.
- Densities: `dlnorm` and `dshash` now call RTMB's `dlnorm()` and
  `dSHASHo()`. Together with `dmvnorm()` (above), every density RTMB offers
  is now RTMB's. `dpois` stays jaba's own, so that λ = 0 (a structural-zero
  class) stays finite.
- `simulate()` works for jaba fits. The generated objective marks the observed
  variables with `RTMB::OBS()`, so RTMB's `obj$simulate()` draws new data at
  the estimate, and the Laplace-integrated random effects are drawn again from
  their priors (`random = TRUE` returns them too). `RTMB::checkConsistency()`
  now also works on `fit$model$obj`. The objective is unchanged; all golden
  values are the same.
  - jaba's own densities draw too. Ordinal, partial-credit and category
    densities draw by computing each category's probability with the density
    itself. SHASH, asymmetric Laplace, inverse gamma, zero-inflated Poisson,
    and the logit, probit and cloglog Bernoulli and binomial forms have their
    own draws.
  - Grid-integrated latent variables (`sr`, including adaptive quadrature)
    are drawn from their prior, like the Laplace ones. For an adaptive fit,
    `simulate()` uses the Laplace-taped objective (`$laplace_obj`).
- `simulate(engine = )`: jaba's own forward sampling over the IR (`"ir"`)
  next to RTMB's `obj$simulate()` (`"rtmb"`).
  - The IR engine works through the declarations in computation order. It
    draws observed variables (missing elements too) and latent variables
    (Laplace, grid and summed-out discrete). Every other parameter stays at the
    estimate, including the reparameterized ones such as the default ordinal
    cut points. Rows of one declaration that do not depend on each other are
    drawn in one vectorized call.
  - It covers what RTMB cannot draw: latent classes and mixtures
    (`marginalize`), `dcat` data, grouped multivariate normal rows, matrix
    algebra in CFA models, Gibbs discrete parameters and truncation (`T()`,
    `lower =`).
  - `"auto"` (the default) uses RTMB and falls back to IR. It goes straight to
    IR when RTMB would draw wrongly:
    - Summed-out classes: the class densities overwrite each other's draw, so
      only the last class is kept.
    - Truncated variables: RTMB draws without the bounds.
  - Fixed: the RTMB engine drew at `last.par.best`, the estimate of an earlier
    fit of the same object, instead of the parameters asked for. It now uses
    `last.par`.
  - When RTMB does not draw an observed variable it leaves it out of its
    result without an error (a registered density that only reads `x`). This
    is now caught.
  - Coverage (`bench/golden/simulate_coverage.R`): of 296 suite models, the
    IR engine simulates 293 and RTMB 224. The 3 left are `loglik()`
    outcomes. On the 224 that both simulate, the script compares the two
    engines' draws: overall mean, SD and per-element means. Nothing is left
    flagged once checked with 400 draws (heavy tails such as HPV make SDs
    noisy, so they were checked by quantiles).
- `bench/golden/golden.R` sets a fixed seed at the start of every test. Some
  tests draw data without a seed, so a new test earlier in the suite changed
  their data. Each step of the rewrite is checked against `golden.csv`: 282
  models, 0 differ.

# jaba 0.5.0 (2026-12-05)

## ELGM

- New `jaba_latent()`: posterior means, SDs and quantiles of the latent
  variables, averaged over the outer posterior (a mixture over the ELGM nodes
  or over MCMC draws; Stringer, Brown & Stafford, 2023). In eight schools the
  means are within 0.02 of the closed form. The plug-in SDs at the mode are
  4.4 to 4.9 against true 6.2 to 8.1.
- `jaba_elgm()`, `jaba_mcmc("mh")` and `jaba_mcmc("stan")` now find the mode on
  the unconstrained scale and move the inner quadrature there. In eight schools
  τ's original-scale mode is 0. Before this change ELGM reported E[τ] = 7e-6
  and MH had R-hat 14.
- Fixed: the one-step Newton re-centring of 0.4.3 did not move. `Matrix::solve()`
  reused a stale factorization cached on TMB's Hessian. Its accuracy claims
  measured extrapolation only.
- `$checks` (printed): the largest gradient at the mode, the condition number
  of the scaled Hessian, non-finite grid points, and log p(y) by importance
  sampling (`check_draws = 200`). The importance-sampling estimate uses an
  equal Gaussian/t(6) mixture at the mode in antithetic pairs, and comes with
  its SE and the Pareto k. It replaces a comparison with a coarser grid, which
  shares most of the grid's error. For the 2PL with d = 16 that comparison
  showed 0.0035 where the error is 0.06. The check costs about as much as 200
  grid points; `check_draws = 0` skips it.
- Faster adaptive quadrature. The rounds stop once the estimate stops moving
  (a fixed-point iteration, Schilling & Bock, 2005). The unit structure is
  computed once, and one-dimensional units skip the per-unit loop. The 2PL with
  d = 16 and 3000 persons takes 8 s instead of 14.6 s, with log p(y) unchanged.
- `jaba_elgm(quantiles = "sir")` now takes the means and SDs from importance
  sampling too, not only the quantiles. It uses `sir_draws = 10000` draws,
  evaluated on `cores`, with the sampler of `$checks`. With many outer
  parameters the grid's SDs can be too small. For the 2PL with d = 16, sparse
  levels 3 and 4 were up to 8% below importance sampling; with
  `quantiles = "sir"` the error is 2.8%. `jaba_draws(method = "sir")` uses
  the same sampler and gains `cores`. It returns the Pareto k as an
  attribute, and it no longer evaluates its proposals one at a time.
- `bench/elgm/` (not in the package): stage timing and grid accuracy against
  brute force, a product grid and importance sampling. Run it before claiming
  speed or accuracy. A central composite design (as in INLA) was tried there
  and not adopted: on the 2PL its mean error was 0.12 SD against 0.017 for the
  sparse grid.

## Front end

- nimble is no longer needed. jaba reads the BUGS code itself (`bugs_ir()`),
  including `T()` truncation, `dinterval()` censoring and the multivariate
  distributions (`dmnorm`, `dwish`, `dinvwish`), standardized as nimble does.
  nimble is no longer in Depends or Suggests, so `library(jaba)` no longer
  attaches it: write the code inside `quote({ ... })`.
  `nimble::nimbleCode({ ... })` returns the same object and still works when
  nimble is installed.
- The tests no longer need nimble. Its results for the reference models
  (nodes, graph, distributions, standardized parameters, and `calculate()` for
  13 densities) are saved in `tests/testthat/testdata/nimble_reference.rds`.
  `bench/golden/make_nimble_reference.R` regenerates them; it was made with
  nimble 1.4.1.
- `bench/golden/golden.R` records the objective value of every model the test
  suite builds, at the start and at a moved point (`record`). After a change to
  the front end, `check` lists the models that differ.
- Checked before removing nimble: the full test suite was run with both
  readers; all 213 models built by both start from the same objective value
  and the same parameters. Parsing over the suite took 2.7 s instead of 181 s,
  and the suite 148 s instead of 381 s.
- `jaba_register()` no longer needs a nimble registration of the new name.
- Parameters are listed in the order they are declared in the code (as in Stan
  and PyMC); priors jaba adds come last.
- Removed: the `nimble` element of model objects and the
  `options(jaba.frontend =)` switch of the transition.

# jaba 0.4.2 (2026-12-04)

- Bayesian estimators with quadrature for the latent variables (the default for
  1–2-dimensional continuous units): the quadrature is now re-centred at each
  value of the outer parameters (each AGHQ node of `method = "bayes"`, each
  Metropolis step of `method = "mcmc"`, each SIR proposal of `jaba_draws()`).
  Before, the grid stayed at the conditional modes under the posterior mode,
  which is accurate near the mode but can be far off in the tails when the
  latent posteriors are sharp. In the HPV example of Plummer (2015) the log
  posterior at θ₂ = 34 was off by 130 and the posterior SD of θ₂ came out 2.13
  instead of 2.83; it is now 2.82 (brute-force reference 2.825). In Seeds the
  error in the right tail of σ was about 0.4 on the log scale. The posterior
  mode, and therefore ML and `k = 1`, are unchanged. `method = "stan"` still
  uses the grid at the mode (tmbstan needs one fixed tape) and says so.
  Tests compare the objective with `integrate()` per unit (HPV, Seeds) and the
  HPV posterior with a brute-force grid.

# jaba 0.4.1 (2026-12-04)

- `jaba(code, data, method = "vi")` runs `jaba_vi()`, so all four estimators
  go through the one entry point (`"ml"`, `"bayes"`, `"mcmc"`/`"stan"`,
  `"vi"`); `vi_method = "draws"` selects fixed draws. Checked: `jaba(method =)`
  gives the same estimates, SEs, log p(y) and MCMC draws as calling
  `jaba_ml()`, `jaba_elgm()`, `jaba_mcmc()` and `jaba_vi()` directly.

# jaba 0.4.0 (2026-12-04)

New estimator (2026-12-04):

- `jaba_vi()`: Gaussian variational approximation of the continuous latent
  variables, one `q_i = N(m_i, L_i L_i')` per unit with a full covariance,
  estimated with the outer parameters by maximizing the ELBO. Expectations
  use nodes shared by all units. With `method = "gh"` each density term gets
  its own rule: a 1-D Gauss–Hermite rule on the marginal of `q` when it uses
  one latent element, `2 d` sigma points for a normal prior whose parameters
  contain no latent variables (exact, it is quadratic), and the `q^d`
  product rule only for terms that use several latent elements. A
  between-item MGRM is then `q + 2K` model evaluations for any `K` (K = 4,
  q = 15: 23 evaluations, 1.3 GB, ELBO within 1e-8 of a hand-written GVAQ;
  the product rule needed 15^4). `method = "draws"` uses fixed
  standard-normal draws for every term (DADVI). The tape size is estimated
  before taping; above half the available memory `jaba_vi()` switches to
  an atomic tape (one model evaluation recorded once and called at every
  node; `options(jaba.vi_tape = "expand" / "atomic")` to choose). MGRM
  K = 2 with 244 evaluations: 3.6 GB and 198 s expanded, 1.1 GB and 497 s
  atomic, same ELBO. Starts from the Laplace
  mode and curvature at the given outer values (pass a `jaba_ml()` fit).
  Standard errors invert the Schur complement of the -ELBO Hessian in the
  outer parameters. `summary()`, `vcov()`, `jaba_delta()` and
  `summary(scale = "original")` work as for `jaba_ml()`; `logLik()` and
  `anova()` refuse (the ELBO is a lower bound). `$vi$latent` gives the mean
  and SD of `q` for every latent element. Checks: for Gaussian random
  intercept and random intercept-and-slope models the ELBO equals the
  log-likelihood (1e-13) and the estimates and SEs equal `jaba_ml()`; for a
  logit GLMM the ELBO is 0.013 below the adaptive-quadrature log-likelihood.

Fixes from a review of the whole package (2026-12-04). Each of these gave a
wrong number without a warning before:

- A truncated latent variable (`u[i] ~ T(dnorm(0, 1), 0, )`) was integrated
  over the whole grid or real line (-logLik 41.05 against the exact 48.92).
  The fixed `sr` grid must now lie inside the `T()` bounds; Laplace and
  adaptive quadrature refuse `T()` and `dunif` latent variables.
- A deterministic variable defined only in part (`mu[1] <- a` while the code
  uses `mu[2]`) set the undefined elements to 0; now an error.
- The simple interface made `pi` in `cos(2 * pi * t / 12)` an estimated
  parameter; an unindexed R constant is now a constant.
- A named `lower`/`upper` such as `c(b1 = 0)` was applied to every
  parameter; it now bounds only the named variable.
- An estimate stopped by the range of a prior (`b1 ~ dunif(-1, 1)` with true
  value 2) printed as an ordinary converged fit; `print()` now names the
  bound and the prior.
- A standard deviation whose MLE is 0 stopped at log(SD) = -5 with SE 3.7
  and no warning. Log-scale parameters whose -logLik is flat towards the edge
  now get an NA SE and a warning in `summary()`.
- Collinear but identified regressions (uncentered quadratic, r = 0.9987)
  had all SEs set to NA. The ridge rule now walks along the direction and
  keeps the SEs (equal to `lm()`) when the likelihood rises as a quadratic
  would; it only warns.
- Mixtures started at the default values (every class the same) stopped at
  the one-class saddle with convergence 0. `jaba_ml()` now warns when all
  units have the same class posterior, and `jaba_ml(n_starts = )` runs
  several starts and keeps the best (`$starts` lists them).
- Observed values of a `marginalize` variable outside 1..K masked every
  class (objective 5e12, convergence 0); now an error.
- `sr_adaptive = 1` with centers fixed within a round estimated a
  random-effect SD of 12.3 against 1.80 from `glmer`'s Laplace; one point now
  fits the Laplace approximation. Weights need at least 2 points.

Stability:

- `jaba_elgm()` failed and `jaba_mcmc(method = "mh")` returned frozen chains
  when the posterior mode was on a bound.
- `jaba_casewise()` returned an all-NaN `ipc` when an estimate was on a
  bound; it now uses the same covariance as `vcov()`.
- The numerical Hessian under a Laplace layer gave NA SEs for data on a tiny
  scale (step 1e-3 for an SD of 5e-5); the first step now shrinks until the
  difference is finite.
- Adaptive quadrature: a negative -logLik in an intermediate round no longer
  warns "Do not use this fit" when the returned fit is fine; a warning says
  when the centers have not settled after 10 rounds (relative tolerance).
- Default PC priors on link scales use U = 3 instead of 1 (P(SD > 3) = 0.01):
  with 150 clusters the old prior pulled a logit random-effect SD from 1.93
  (ML) to a posterior median of 1.73.

Workflow additions (nothing renamed; old calls work as before):

- `jaba_elgm()` and `jaba_mcmc()` accept a `jaba_ml()` fit and start from
  its estimates; a `start` of the wrong length is an error.
- `summary(fit, scale = "original")`: one row per estimated element as
  written in the BUGS code, including deterministic variables computed from
  the estimates, with delta-method SE, z, p and Wald intervals (log-scale
  intervals and no test against 0 for positive parameters; symmetric
  matrices list their lower triangle).
- `nobs()` (independent units, used by `BIC()` and `jaba_fit_indices()`),
  `anova()` for likelihood-ratio tests of nested fits (refuses Bayesian and
  weighted fits; warns when the fits integrate differently).
- `summary()` and `vcov()` for `jaba_elgm()`/`jaba_mcmc()` results;
  `jaba_moment()` also works on MCMC draws and `k = 1`, and with
  `values = TRUE` passes `f` the original-scale values.
- `fitted()`, `residuals()` and `simulate()` stop with a pointer to
  `jaba_casewise()`, `post_class()` and `jaba_delta()` instead of returning
  `NULL`; `jaba_draws()`, `jaba_moment()` and `post_class()` say what to do
  when given the wrong kind of result.
- Explicit layers (`fixed = `): loop sizes may be in `data`, and missing
  starting values are taken from the priors in the code.
- `latent = list(quadrature = , grid = , laplace = , sum = )`: the method
  names that `print()` shows.
- Messages: `sr_grid` ignored under adaptive quadrature; `inits` names not in
  the code; a data name the code does not use; a misspelled name in
  `jaba_delta()`; `jaba_fit_indices(y = )` for discrete data (the
  chi-square needs normal outcomes); a posterior-mode search that stopped
  with a small gradient no longer warns.

- `jaba_delta()` and the original-scale table treated every parameter as
  lacking an SE when one parameter (a SD estimated at 0) had none; now only
  functions that depend on that parameter lose their SE.
- `bench/sim_quadrature/`: ADEMP simulation of Laplace, adaptive quadrature
  (5 and 10 points) and a fixed grid for a logit random intercept with 5 to
  40 observations per unit.

Internal clean-up (same results; the full test suite is unchanged):

- One per-unit Gauss–Hermite grid (`unit_quadrature()`) for case-wise
  results, weights and the memory-saving tape, and one outer `nlminb()`
  (`outer_nlminb()`) for `jaba_ml()` and weighted fits, which now also go
  through `new_fit()` (NaN-evaluation count, refinement code, -logLik check).
- When a unit's posterior curvature is not positive definite, the grid falls
  back to a diagonal scale; this is now counted and reported once.
- `jaba_rotate()` SEs use `vcov(fit)` (sandwich for weighted fits, NA for
  parameters at a bound) and the Richardson Jacobian of `jaba_delta()`; a
  rotation that did not converge warns.
- `jaba_mcmc(method = "stan")`: bounds and draws are placed by position, so
  `jaba_rtmb()` models whose parameter list starts with the random effects
  are summarized correctly; its summary column is `ess` (as for MH), so the
  low-ESS note prints; original-scale summaries also for one MH chain and
  for Stan.
- `jaba_elgm()`: the low-ESS warning of the SIR quantiles (sparse grid) is
  no longer hidden; a mode search that did not converge warns; `k = 1` stops
  with a message when the Hessian at the mode is not positive definite.
- One memory probe (MemAvailable, `ulimit -v`, and the cgroup limit inside
  containers) for fixed-grid and adaptive checks.
- The ordered logit and probit densities share one function.

- `vcov(fit)` returns the covariance matrix of the outer estimates (the
  inverse Hessian; `NA` rows for parameters without an SE), and
  `summary(fit)` attaches it as `attr(, "cov")`.
- `jaba_delta(fit, fun)`: delta-method SEs, z tests and intervals for any
  function of the estimates, for example `\(v) c(indirect = v$a * v$b)`.
  `jaba_wald(fit, fun)` tests `fun(values) = 0` jointly (chi-square). Both
  agree with the closed forms from `lm()` to 1e-7.
- `jaba_ml(..., weights = w)`: unit (cluster) weights, such as level-2
  sampling weights. Each unit's marginal log-likelihood is multiplied by its
  weight (pseudo-ML, adaptive Gauss–Hermite per unit), with sandwich SEs in
  `summary()` and `vcov()`. Weights of 1 give the ML fit (`lmer` to 1e-6);
  integer weights give the same fit as duplicated clusters.
- Memory-saving quadrature tape: when the expanded adaptive-quadrature tape
  would not fit in memory and the model has no Laplace layer, jaba records
  the whole model at one grid point once (an RTMB atomic) and calls it at
  every grid point, instead of expanding every point into the tape. Same
  −logLik and estimates; for a 2-D ordinal CFA with 3000 persons and 15
  points the peak memory drops from 2.9 to 0.4 GB. Choose with
  `options(jaba.quad_tape = "auto" | "expand" | "atomic")`. Under a Laplace
  layer it is not used: TMB treats the atomic as dense, which made each
  evaluation about 50 times slower in a test.
- Adaptive quadrature estimates its memory before fitting and warns when the
  estimate exceeds half the available memory (`MemAvailable`, `ulimit -v`),
  naming a number of points that fits. The estimate counts the data
  evaluations on the grid (a full Cholesky factor assumed) times a measured
  cost per evaluation (1.5 KB, plus 9 KB per Laplace variable); for the
  three-level categorical CFA it gives 7.6 GB against 8 GB measured.

- `jaba(code, data, method = "ml")`, `method = "bayes"` (ELGM), `"mcmc"`
  (MH) or `"stan"` (NUTS) builds and fits in one call; settings of the
  estimator follow in `...`. Bayesian methods build with `bayes = TRUE` once
  instead of rebuilding. The separate functions stay.
- `dordlogit(eta, cut[1:K])`: ordered logit on the log scale, vectorized
  (also with per-item cut points `cut[item[i], 1:K]`). Cut points without a
  prior get an ordered default. Matches `ordinal::clm()`/`clmm()`. The GRM
  written with it is about 3.5 times smaller (PISA: 58k instead of 203k
  nodes) and no longer runs out of memory in `summary()`.
- `jaba_values()` also returns quantities computed only from the estimated
  parameters (such as `cut` built from gaps) and hides jaba's helper
  variables.
- `bench/books/`: the 28 textbook and paper examples written in jaba.
- `tutorials/blimp/`: chapters 4–7 of the Blimp 4 User's Guide (78
  examples) rewritten in BUGS for jaba, as a Quarto book comparing jaba with
  Blimp's posterior medians. Fixes from that work:
  - `dordprobit(eta, cut[1:K])`: ordered probit (Blimp's ORDINAL), the same
    way as `dordlogit`. Matches `ordinal::clm(link = "probit")`.
  - A partly observed discrete variable (`d[i] ~ dbern(...)` or `dcat` with
    `NA`s) used as a predictor is summed over its classes for the missing
    units only. It used to stop with "also in `data`".
  - A missing value nothing depends on (a missing `dbern` outcome, say) is
    skipped instead of being made latent.
  - A vector whose prior covers only some elements (`b[1] ~ dnorm(...)` with
    `b[2]` also used) stops with a message; the other elements used to be
    held at their starting values while printed as estimated.
  - Automatic layers no longer split the latent variables of one unit between
    quadrature and Laplace (Blimp 6.12 gave a wrong −logLik with gradient
    1e11); Laplace on top of quadrature is kept for higher-level effects.
  - Adaptive quadrature orders the elements of each unit by how much data
    depends on them before the Cholesky step. With the reverse order the SR
    tape grew past 20 GB in round 2 (d07 three-level categorical CFA, which
    now reaches 9785.0545 against RTMB 9785.06); the failure looked like a
    re-centering problem and now says that memory may be the cause.
  - `jaba_ml(fit$model, start = fit$par)` works after adaptive quadrature.
  - A complex Hessian from RTMB is taken as real when its imaginary part is
    0, and otherwise gives `NaN` standard errors instead of a LAPACK error.

- Simple interface: `jaba_ml(code, data, latent = "theta")` builds and fits
  in one call (also `jaba_elgm()`, `jaba_mcmc()`). One list holds data and
  constants (split by whether a name is on the left of `~`; factors become
  codes); starting values come from the priors; unknowns whose distribution
  involves other unknowns, discrete unknowns and missing values are latent
  without being named; jaba picks adaptive quadrature, Laplace or the exact
  sum, and positive or `dwish` parameters get log or log-Cholesky scales.
  `print()` lists how each unknown is handled and notes a large gradient. A
  per-person unknown with a known prior that is left as a parameter warns.
  A missing loop size is named in the error. Tutorial `tutorials/quickstart.md`
  (and `quickstart-zh.md`), revised after two rounds with undergraduate testers.
- Priors are optional in the simple interface: unknowns without a `~` line get
  default priors chosen from where they appear (PC priors `dpc_sd()` /
  `dpc_prec()` with P(SD > U) = 0.01 for standard deviations and precisions,
  wide normals for coefficients, uniform for probabilities, Dirichlet(1) for
  class proportions; U from the data scale). `print()` lists them. Product
  factors such as 2PL slopes start at 1 instead of 0.
- `jaba_elgm()` picks the grid: product up to 6 outer parameters, sparse
  (quantiles from SIR draws) beyond. Positive parameters are also summarized
  on the original scale (`$summary_orig`, posterior moments of v itself).
  `jaba_mcmc(method = "mh")` runs 4 chains by default and reports split R-hat.
  `jaba_moment()` names the parameters by their summary labels.
- `jaba_rtmb()`: a `jaba_model` from a hand-written RTMB objective, so
  `jaba_ml()`, `summary()`, `jaba_elgm()`, `jaba_mcmc()` work on models not
  written in BUGS (design notes in `bench/design/estimation-engine.md`).
- `sr_adaptive` starts from the starting values instead of a Laplace fit,
  which diverged for the 2PL on LSAT6.
- Hyperparameters that reach the data only through other unknowns
  (`tau` in `u ~ dnorm(0, sd = tau)`) are now required to be in a layer.
- Plainer `summary()` warnings for boundary and unidentified parameters.

- `jaba(sr_adaptive = q)`: adaptive Gauss–Hermite quadrature for `sr`
  variables (Laplace start, per-unit centers and scales, re-centered until
  the log-likelihood is stable). Mplus UG 6.6: 17.7 s to 3.7 s; 5.13: 90 s
  to 11 s; 10.1: 30 s to 3.3 s, same log-likelihoods.

- `jaba_casewise()`: per-unit marginal log-likelihoods (adaptive
  Gauss–Hermite over each unit's latent variables), case-wise scores, EAPs
  and individual parameter contributions; units are found from the graph.
  `jaba_ipcr()`: IPC regression on unit covariates. Scores and EAPs equal
  mirt for a 2PL.

- `jaba_rotate()`: EFA rotation (geomin, oblimin, varimax, ...) with
  delta-method SEs; equal to Mplus UG 4.1 and lavaan::efa (observed
  information).
- `dshash()` (sinh-arcsinh, = gamlss SHASHo, with its CDF for `T()` and
  censoring) and `dald()` (asymmetric Laplace, Bayesian quantile regression),
  registered with nimble automatically.
- Tests: Cox regression as a counting-process Poisson model (= coxph,
  Breslow), MNLFA (= the mnlfa package; jaba 4 s against 162 s).
- Mplus comparison (tutorials/compare-mplus.md) extended to EFA (4.1), LMS
  (5.13), multiple groups (5.14), individually varying times (6.12), Cox
  (6.20), latent transition analysis (8.13), three levels (9.20) and a
  two-level mixture (10.1, where jaba finds a 0.033 higher maximum at the
  variance boundary). The "cannot do" table now lists only what is untested
  or not implemented.
- `jaba_values()` returns elements set by declarations (`lam[1, 2] <- 0`)
  instead of `NA`.

- Censored data: `c[i] ~ dinterval(y[i], cut)` with `NA` in `y` for the
  censored rows (equals survreg and Mplus UG 3.2).
- `jaba_fit_indices(x = )`: saturated model conditional on covariates
  (equals Mplus UG 3.11 and lavaan `fixed.x = TRUE` with FIML).
- A `ddirch` probability vector in `fixed` is estimated on the simplex
  (additive log ratios, K - 1 parameters). Before, its elements were free and
  the estimates did not sum to 1.
- `jaba_register()` documents that nimble must know the new name.

- Missing covariates: a modeled data variable with `NA`s can be put in
  `random` or `sr`; its missing elements are integrated out (equals lavaan
  FIML in a test).
- `jaba_fit_indices()`: AIC, BIC, aBIC; chi-square, CFI, TLI, RMSEA (90% CI)
  for continuous outcomes, with an EM saturated model under missing data.
  Equal to Mplus on User's Guide examples 5.1, 6.1 and 11.1.
- `marginalize` accepts a single binary node per unit (`z[i] ~ dbern()`),
  for zero-inflated models; `dpois` is finite at lambda = 0.
- Variables with some elements fixed by a declaration (`m[1] <- 0`) and the
  others in `fixed` without a prior.
- `tutorials/compare-mplus.md`: 25 Mplus User's Guide examples refitted.

- Fixes from an adversarial review (silent wrong results):
  `sum(W[1:2, 1:2])` kept only the diagonal; the Gibbs prior of a discrete
  parameter was dropped; observed values of a `marginalize` variable were
  summed over; random effects reaching a mixture through deterministic
  nodes escaped the Laplace guard; `dunif` data with estimated bounds;
  `map` mislabelled parameters and dropped their bounds.
- `T(L, U)` truncation is computed (log(F(U) - F(L)) is subtracted) instead
  of being refused, so truncated priors work with `bayes = TRUE`.
- Missing data patterns other than scalar responses stop with a message.
- Internals: one outer-Hessian path (`outer_hessian()`), the numerical
  Hessian reuses the gradients of the chosen step, the sr grid check runs
  once per `jaba_ml()`, `model$args` (a second copy of the input) is gone,
  `jaba_eb()` (same as `jaba_elgm(k = 1)`) is removed, and the blavaan
  two-stage start keeps all user options.

- `marginalize` accepts K binary attributes per unit,
  `alpha[i, k] ~ dbern(...)`, and sums them jointly over the 2^K profiles,
  so DINA, LCDM and higher-order CDMs can be written as in textbooks. The
  attribute probabilities may depend on an `sr` variable (higher-order
  models). Checked against the profile `dcat()` form (1e-10) and against
  GDINA on the ECPE data.
- `marginalize` stops with an error when a `random` (Laplace) variable
  enters the declarations summed over the classes: the Laplace
  approximation of a mixture was silently wrong.
- `prod()` and `inprod()` over constant ranges are expanded term by term,
  like `sum()`, so they vectorize; ranges nested inside the argument
  (for example `prod(pow(a[i, 1:K], Q[j, 1:K]))`) are expanded too.
- Probit and complementary log-log links are computed on the eta scale:
  `dbern`/`dbin` with `phi()`/`iprobit()` use log Phi from
  `pnorm(log.p = TRUE)`, and with `icloglog()` use log(1 - p) = -exp(eta).
  Hand-written logistic functions (`1 / (1 + exp(-E))`,
  `exp(E) / (1 + exp(E))`) are recognized as `ilogit()`.
- The outer Hessian is exact AD when there is no Laplace layer (only `sr`
  and `marginalize`), in `summary()` and in AGHQ (carried to the
  unconstrained scale by the chain rule). With a Laplace layer it is still
  numerical differences of the AD gradient, since TMB has no Hessian for
  the Laplace approximation.
- `summary()` inverts the Hessian directly instead of calling
  `sdreport()`.
- Faster code for large models: self-referencing declarations (cumulative
  sums over categories) are vectorized level by level, constant-range sums
  and log-sum-exps (`sum(x[p, i, 1:K])`, softmax denominators) are
  expanded, and the sr grid check recomputes only the nodes it probes.
  TPPCM with 2400 persons: build 34 -> 8.5 s, `jaba_ml()` 24 -> 0.6 s,
  `summary()` 46 -> 1 s.
- `jaba()` accepts BUGS/JAGS model text or a file path; JAGS truncation
  `T(a, b)` (and WinBUGS `I(a, b)`) is rewritten to nimble's form. The JAGS
  code written by `birt::jags_code()` fits unchanged.
- Comparison tutorials against tppcm/TAM, birtRcpp, birt and kits in
  `tutorials/`.
- LICENSE.md (GPL-3) added.

# jaba 0.3.0 (2026-12-03)

## API

- One build function, `jaba()`, and three estimators: `jaba_ml()`
  (maximum likelihood or posterior mode), `jaba_elgm(k)` (Gaussian at the
  mode for `k = 1`, AGHQ/ELGM otherwise) and `jaba_mcmc(method = "mh" |
  "stan" | "gibbs")`. The 0.2 functions `jaba_eb()`, `jaba_aghq()`,
  `jaba_stan()`, `jaba_mh()` and `jaba_gibbs()` are now internal.

## Numerical stability

- `dbern`/`dbin` with `ilogit(eta)` are computed on the logit scale
  (`dbinom_robust`), including nimble's lifted `ilogit` nodes.
- `exp()` links are computed on the log scale: `dpois(exp(eta))` and
  `log(lambda) <- eta` use a log-rate Poisson density, softmax
  probabilities `e[k] / sum(e[1:K])` are normalized with log-sum-exp
  (in `dcat()` and in `marginalize`), and `log(exp(E))` is simplified.
- `summary()` and AGHQ use a scale-aware outer Hessian: central
  differences of the AD gradient with a per-parameter step that shrinks
  until the curvature settles. `sdreport()`'s default fixed step gave
  wrong SEs for parameters on a tiny scale.
- `summary()` sets SEs to `NA` (with a warning) for estimates at a bound,
  on a likelihood ridge, or running off to infinity; the runaway test
  steps along the flagged direction, so it does not depend on the
  parameter scale.
- nlminb's "NA/NaN function evaluation" warnings are muffled and counted
  in `fit$n_nan_eval`.

## Diagnostics

- `jaba_ml()` warns when an `sr` grid step exceeds the prior SD at the
  estimate, and checks the grid range: with `check_grid` (default: when
  the prior mass outside the grid exceeds 1e-10 and the build took under
  10 s) it widens every grid and recomputes -logLik; otherwise it checks
  the prior mass outside the grid.
- `jaba()` estimates the memory needed when `sr` and `random` are mixed
  and warns when it exceeds half the available memory.

## Bug fixes

- Memory leak: nimble models no longer keep the build frame (and the
  RTMB tapes) alive; nimble's per-model R5 classes are freed.

# jaba 0.2.0

- Bayesian outer layer (`bayes = TRUE`): EB, AGHQ (product and sparse
  grids), tmbstan, SIR draws, MH and Gibbs; `blavaan_posterior()`.

# jaba 0.1.0

- BUGS model parsed by nimble, objective generated for RTMB; layers
  `fixed`, `random`, `sr`, `marginalize`, `pd_par`; `jaba_ml()`;
  `blavaan2bugs()`.
