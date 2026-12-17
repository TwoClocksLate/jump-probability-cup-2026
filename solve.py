#!/usr/bin/env python3
"""
Independent solve of the core mechanism of Jump Trading's Probability Cup 2026
(closed Jul 19, 2026): probability forecasting scored by Brier / Relative
Brier Points (RBP) against the field average on each question.

Question solved: given a crowd probability q and your own noisy signal s
about the true probability p, how far from the crowd should you report?
Answer: shrink. r* = q + a*(s - q), a* = Cov(p-q, s-q) / Var(s-q).
We verify the closed form by Monte Carlo, calibrate the noise scales to the
published tournament aggregates, and check what the published leaderboard
numbers imply about skill vs luck.

Published aggregates used as calibration/verification targets (SportsPredict
post-mortem, group stage): 700 questions (10 per match x 70 matches);
per-question RBP sd for a no-skill forecaster ~17; within-match score
correlation 0.078 (variance inflation 1.70); top-25 averaged +2.93 RBP/q;
leader ~2,000 RBP total; best LLM +1.67 RBP/q. RBP is treated as
100 x (field-average Brier - your Brier) per question, consistent with
those magnitudes.
"""
import numpy as np

rng = np.random.default_rng(20261217)

# ---------- 1. Closed form vs Monte Carlo for optimal shrinkage ----------
# Model (probability space, linear approximation):
#   p ~ true prob, mean mu, var vp
#   q = p + ec,  ec ~ N(0, sc^2)   crowd error
#   s = p + ef,  ef ~ N(0, sf^2)   your signal error, indep of ec
# Report r = q + a (s - q). Expected Brier gain vs reporting q:
#   G(a) = E[(q-y)^2 - (r-y)^2] = 2a Cov(p-q, s-q) - a^2 Var(s-q)
#   Cov(p-q, s-q) = sc^2 ; Var(s-q) = sc^2 + sf^2
#   a* = sc^2 / (sc^2 + sf^2),  G* = sc^4 / (sc^2 + sf^2)

def analytic(sc, sf):
    a = sc**2 / (sc**2 + sf**2)
    g = sc**4 / (sc**2 + sf**2)
    return a, g

def monte_carlo(sc, sf, n=2_000_000):
    mu, vp = 0.442, 0.045  # base rate 44.2% (published); spread of true probs
    p = np.clip(rng.normal(mu, np.sqrt(vp), n), 0.01, 0.99)
    q = np.clip(p + rng.normal(0, sc, n), 0.01, 0.99)
    s = np.clip(p + rng.normal(0, sf, n), 0.01, 0.99)
    y = (rng.random(n) < p).astype(float)
    best = None
    for a in np.linspace(0, 1, 41):
        r = np.clip(q + a * (s - q), 0.001, 0.999)
        gain = np.mean((q - y) ** 2 - (r - y) ** 2)
        if best is None or gain > best[1]:
            best = (a, gain)
    return best

print("== Optimal shrinkage: closed form vs Monte Carlo ==")
for sc, sf in [(0.10, 0.10), (0.10, 0.15), (0.08, 0.12), (0.12, 0.08)]:
    a, g = analytic(sc, sf)
    am, gm = monte_carlo(sc, sf)
    print(f"crowd sd {sc:.2f}  your sd {sf:.2f} | a* analytic {a:.3f} "
          f"MC {am:.3f} | gain analytic {g*100:.3f} RBP/q  MC {gm*100:.3f} RBP/q")

# ---------- 2. What skill do the published numbers imply? ----------
# Invert G* = sc^4/(sc^2+sf^2). Even a perfect signal (sf=0) caps gain at
# sc^2. Top-25 gain 2.93 RBP/q = 0.0293 Brier => crowd sd at least
# sqrt(0.0293) = 0.171 if the top 25 were perfect, which they are not.
print("\n== Implied crowd error from published gains ==")
for label, rbp in [("top-25 avg", 2.93), ("leader", 2000/700),
                   ("best LLM (group)", 1.67), ("cautious entrant*", 1.57)]:
    g = rbp / 100
    print(f"{label}: {rbp:.2f} RBP/q -> min crowd sd if forecaster perfect: "
          f"{np.sqrt(g):.3f}")
print("*1.57 = published revised edge/question of one top-6% entrant.")

# For a plausible crowd sd, what signal sd must top-25 have had?
for sc in [0.18, 0.20, 0.22, 0.25]:
    g = 0.0293
    # g = sc^4/(sc^2+sf^2) -> sf^2 = sc^4/g - sc^2
    sf2 = sc**4 / g - sc**2
    if sf2 > 0:
        a, _ = analytic(sc, np.sqrt(sf2))
        print(f"crowd sd {sc:.2f}: top-25 signal sd {np.sqrt(sf2):.3f}, "
              f"optimal shrink a* {a:.2f} (report {a:.0%} of the way "
              f"from crowd to own signal)")

# ---------- 3. Skill vs luck over 700 questions ----------
print("\n== Tournament variance check (published: sd 17 RBP/q, rho=0.078, "
      "10 q/match) ==")
n_q, sd_q, rho, per_match = 700, 17.0, 0.078, 10
infl = 1 + (per_match - 1) * rho
sd_total = sd_q * np.sqrt(n_q * infl)
print(f"variance inflation {infl:.2f} (published 1.70)")
print(f"no-skill total sd over {n_q} q: {sd_total:.0f} RBP "
      f"(published ~450)")
for label, total in [("top-25 avg total", 2.93 * 700), ("leader", 2000),
                     ("best LLM total", 1.67 * 700)]:
    print(f"{label}: {total:.0f} RBP = {total/sd_total:.2f} sd above zero")

# Monte Carlo of a no-skill field: how big is the best of N by luck alone?
# (Selection effect: leaderboard top is max of many draws.)
for n_entrants in [1_000, 10_000, 50_000]:
    totals = rng.normal(0, sd_total, (200, n_entrants))
    print(f"best of {n_entrants:,} no-skill entrants: "
          f"mean max {totals.max(axis=1).mean():.0f} RBP "
          f"({totals.max(axis=1).mean()/700:.2f} RBP/q) by luck alone")

# ---------- 4. Cost of not shrinking (overconfidence tax) ----------
print("\n== Overconfidence tax: reporting your raw signal (a=1) ==")
for sc, sf in [(0.20, 0.15), (0.20, 0.20), (0.15, 0.20)]:
    a, g = analytic(sc, sf)
    g_raw = 2 * sc**2 - (sc**2 + sf**2)  # G(1)
    print(f"crowd sd {sc:.2f} your sd {sf:.2f}: optimal a* {a:.2f} gain "
          f"{g*100:.2f} RBP/q; raw signal gain {g_raw*100:.2f} RBP/q")
