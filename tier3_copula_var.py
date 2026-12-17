"""
Portfolio credit-loss simulation under a one-factor Gaussian copula.

Model: asset value A_i = sqrt(rho) * Z + sqrt(1 - rho) * eps_i; obligor i
defaults when A_i < Phi^-1(PD_i). Obligor PDs are the Tier 1 scorecard's
out-of-time predictions (oot_scorecard_pd.npy), so the simulation prices the
same portfolio the scorecard was validated on. Equal exposures, LGD = 100%
(loss rate equals default rate; a constant LGD rescales both the Monte Carlo
estimate and the benchmark, leaving their relative gap unchanged).

Benchmark: the Vasicek asymptotic (infinitely granular) portfolio loss quantile
    L_q = mean_i Phi( (Phi^-1(p_i) + sqrt(rho) * Phi^-1(q)) / sqrt(1 - rho) )
The gap between Monte Carlo VaR and the benchmark is the granularity effect:
idiosyncratic risk that a finite portfolio has not diversified away.
"""
import numpy as np
from scipy.stats import norm

RHO = 0.15          # asset correlation (within the Basel retail range)
N = 10_000          # obligors
M = 100_000         # Monte Carlo paths
Q = 0.999           # VaR / ES confidence level
SEED = 42

rng = np.random.default_rng(SEED)

# Obligor PDs: sampled from the scorecard's OOT (2015 vintage) predictions
pd_pool = np.load("oot_scorecard_pd.npy")
pds = rng.choice(pd_pool, size=N, replace=False).astype(np.float64)
print(f"N={N:,} obligors  M={M:,} paths  rho={RHO}  mean PD={pds.mean():.4f}", flush=True)

thresholds = norm.ppf(pds)   # per-obligor default threshold

# Monte Carlo, chunked to bound memory
losses = np.empty(M, dtype=np.float64)
chunk = 2_000
done = 0
while done < M:
    m = min(chunk, M - done)
    Z = rng.standard_normal(m).astype(np.float32)[:, None]      # systematic factor
    eps = rng.standard_normal((m, N)).astype(np.float32)        # idiosyncratic factor
    A = np.sqrt(RHO, dtype=np.float32) * Z + np.sqrt(1 - RHO, dtype=np.float32) * eps
    defaults = A < thresholds.astype(np.float32)
    losses[done:done + m] = defaults.mean(axis=1)               # equal exposure -> loss rate
    done += m
print("simulation done", flush=True)

var999 = float(np.quantile(losses, Q))
es999 = float(losses[losses >= var999].mean())
vasicek999 = float(norm.cdf((norm.ppf(pds) + np.sqrt(RHO) * norm.ppf(Q)) / np.sqrt(1 - RHO)).mean())

print("\n========== RESULTS ==========")
print(f"expected loss rate (mean)      : {losses.mean():.4f}")
print(f"MC VaR  99.9%                  : {var999:.4f}")
print(f"MC ES   99.9%                  : {es999:.4f}")
print(f"Vasicek asymptotic 99.9% level : {vasicek999:.4f}")
print(f"MC VaR vs Vasicek              : {(var999 / vasicek999 - 1) * 100:+.2f}%")
