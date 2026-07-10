"""Grupa 7 — stohastički procesi (Loto 7/39)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4648_k55.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def presence_matrix(draws: np.ndarray) -> np.ndarray:
    x = np.zeros((len(draws), FRONT_N), dtype=float)
    for i, draw in enumerate(draws):
        for n in draw.tolist():
            x[i, n - 1] = 1.0
    return x


def poisson_rates(draws: np.ndarray) -> list[tuple]:
    """Poisson rate λ = broj pojava / T (ceo CSV) — top/bottom."""
    t = len(draws)
    cnt = Counter(draws.reshape(-1).tolist())
    rates = [(n, cnt.get(n, 0) / t) for n in range(1, FRONT_N + 1)]
    rates.sort(key=lambda kv: (-kv[1], kv[0]))
    return rates


def renewal_gaps(draws: np.ndarray) -> dict:
    """
    Renewal: inter-arrival gapovi po broju (ceo CSV).
    mean_gap, current_gap, overdue = current / mean.
    """
    x = presence_matrix(draws)
    t = len(draws)
    out = {}
    for n in range(FRONT_N):
        idx = np.where(x[:, n] == 1.0)[0]
        if len(idx) >= 2:
            gaps = np.diff(idx).astype(float)
            mean_g = float(gaps.mean())
        elif len(idx) == 1:
            gaps = np.array([])
            mean_g = float(t)
        else:
            gaps = np.array([])
            mean_g = float(t)
        last = int(idx[-1]) if len(idx) else -1
        current = (t - 1 - last) if last >= 0 else t
        overdue = current / mean_g if mean_g > 0 else 0.0
        out[n + 1] = {
            "mean_gap": mean_g,
            "current_gap": current,
            "overdue": float(overdue),
            "n_events": int(len(idx)),
            "gap_std": float(gaps.std()) if len(gaps) else 0.0,
        }
    top_overdue = sorted(out.items(), key=lambda kv: (-kv[1]["overdue"], kv[0]))[:15]
    return {"by_number": out, "top_overdue": [(n, d["overdue"], d["current_gap"], d["mean_gap"]) for n, d in top_overdue]}


def hawkes_self_intensity(draws: np.ndarray, decay: float = 0.15) -> list[tuple]:
    """
    Hawkes-like self-excitation: λ_n(T) = μ + Σ exp(-decay * (T-t_i)).
    Veći skor → jači recent self-impulse.
    """
    x = presence_matrix(draws)
    t_end = len(draws) - 1
    rows = []
    for n in range(FRONT_N):
        idx = np.where(x[:, n] == 1.0)[0]
        mu = len(idx) / len(draws)
        exc = 0.0
        for ti in idx:
            exc += np.exp(-decay * (t_end - ti))
        lam = float(mu + exc)
        rows.append((n + 1, lam, float(exc), float(mu)))
    rows.sort(key=lambda t: (-t[1], t[0]))
    return rows


def ising_pair_couplings(draws: np.ndarray, top_k: int = 15) -> list[tuple]:
    """
    Ising/MRF proxy: J_ij ≈ cov(s_i, s_j) na spinima s=±1 (presence→±1).
    Top |J|.
    """
    x = presence_matrix(draws)
    spins = 2.0 * x - 1.0
    # cov bez deljenja n-1 dovoljno za rangiranje
    c = np.cov(spins, rowvar=False)
    rows = []
    for i in range(FRONT_N):
        for j in range(i + 1, FRONT_N):
            rows.append((i + 1, j + 1, float(c[i, j])))
    rows.sort(key=lambda t: (-abs(t[2]), t[0], t[1]))
    return rows[:top_k]


def hmm2_sum_states(draws: np.ndarray, n_iter: int = 25) -> dict:
    """
    Jednostavan 2-stanja HMM na sumi kola (Gaussian emisije, EM).
    Vraća π, A, mean/var emisija, poslednje stanje (Viterbi).
    """
    y = draws.sum(axis=1).astype(float)
    t = len(y)
    # init
    pi = np.array([0.5, 0.5])
    a = np.array([[0.9, 0.1], [0.1, 0.9]])
    mu = np.array([y.mean() - y.std(), y.mean() + y.std()])
    var = np.array([y.var(), y.var()]) + 1e-6

    def emit(k: int) -> np.ndarray:
        return np.exp(-0.5 * (y - mu[k]) ** 2 / var[k]) / np.sqrt(2 * np.pi * var[k])

    for _ in range(n_iter):
        e0, e1 = emit(0), emit(1)
        # forward
        alpha = np.zeros((t, 2))
        alpha[0] = pi * np.array([e0[0], e1[0]])
        c0 = alpha[0].sum() + 1e-300
        alpha[0] /= c0
        scales = [c0]
        for i in range(1, t):
            alpha[i] = (alpha[i - 1] @ a) * np.array([e0[i], e1[i]])
            c = alpha[i].sum() + 1e-300
            alpha[i] /= c
            scales.append(c)
        # backward
        beta = np.zeros((t, 2))
        beta[-1] = 1.0
        for i in range(t - 2, -1, -1):
            beta[i] = a @ (np.array([e0[i + 1], e1[i + 1]]) * beta[i + 1])
            beta[i] /= scales[i + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True) + 1e-300
        xi = np.zeros((t - 1, 2, 2))
        for i in range(t - 1):
            num = np.outer(alpha[i], np.array([e0[i + 1], e1[i + 1]]) * beta[i + 1]) * a
            xi[i] = num / (num.sum() + 1e-300)
        pi = gamma[0]
        a = xi.sum(axis=0)
        a /= a.sum(axis=1, keepdims=True) + 1e-300
        for k in range(2):
            w = gamma[:, k]
            sw = w.sum() + 1e-300
            mu[k] = float((w * y).sum() / sw)
            var[k] = float((w * (y - mu[k]) ** 2).sum() / sw) + 1e-6

    # Viterbi
    e0, e1 = emit(0), emit(1)
    delta = np.zeros((t, 2))
    psi = np.zeros((t, 2), dtype=int)
    delta[0] = np.log(pi + 1e-300) + np.log(np.array([e0[0], e1[0]]) + 1e-300)
    for i in range(1, t):
        for k in range(2):
            vals = delta[i - 1] + np.log(a[:, k] + 1e-300)
            psi[i, k] = int(np.argmax(vals))
            delta[i, k] = vals[psi[i, k]] + np.log([e0[i], e1[i]][k] + 1e-300)
    path = np.zeros(t, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for i in range(t - 2, -1, -1):
        path[i] = psi[i + 1, path[i + 1]]

    return {
        "pi": [float(x) for x in pi],
        "A": a.tolist(),
        "mu": [float(x) for x in mu],
        "var": [float(x) for x in var],
        "last_state": int(path[-1]),
        "state_counts": {0: int((path == 0).sum()), 1: int((path == 1).sum())},
        "next_state_probs": [float(x) for x in a[path[-1]]],
    }


def kalman_local_level(draws: np.ndarray) -> dict:
    """
    State-space / Kalman local level na sumi (struktura dinamike).
    Predikcija sledeće sume.
    """
    y = draws.sum(axis=1).astype(float)
    # Q, R heuristika
    q = float(np.var(np.diff(y))) * 0.1 + 1e-6
    r = float(np.var(y - np.convolve(y, np.ones(5) / 5, mode="same"))) + 1e-6
    x = float(y[0])
    p = 1.0
    xs = []
    for obs in y:
        # predict
        p = p + q
        # update
        k = p / (p + r)
        x = x + k * (obs - x)
        p = (1 - k) * p
        xs.append(x)
    # one-step ahead
    x_pred = xs[-1]
    return {
        "last_level": float(xs[-1]),
        "pred_next_sum": float(x_pred),
        "q": q,
        "r": r,
    }


def learn_next_rule(draws: np.ndarray) -> dict:
    """
    Pravilo next iz grupe 7:
    skor = renewal overdue + Hawkes intensity + blaga frekvencija;
    target_sum iz Kalman predikcije.
    """
    ren = renewal_gaps(draws)["by_number"]
    hawk = {n: lam for n, lam, _, _ in hawkes_self_intensity(draws)}
    max_h = max(hawk.values()) if hawk else 1.0
    max_ov = max(d["overdue"] for d in ren.values()) if ren else 1.0
    freq = Counter(draws.reshape(-1).tolist())
    max_f = max(freq.values()) if freq else 1

    # Ising: skor sa last draw (privlačenje/odbijanje)
    couplings = {(a, b): j for a, b, j in ising_pair_couplings(draws, top_k=10_000)}
    last = [int(v) for v in draws[-1].tolist()]

    number_score = {}
    for y in range(1, FRONT_N + 1):
        s = (ren[y]["overdue"] / max_ov) * 1.2 + (hawk[y] / max_h) * 0.8
        for x0 in last:
            if x0 == y:
                continue
            key = (min(x0, y), max(x0, y))
            s += 0.3 * couplings.get(key, 0.0)
        number_score[y] = s + 0.15 * (freq.get(y, 0) / max_f)

    kal = kalman_local_level(draws)
    return {
        "number_score": number_score,
        "last_draw": last,
        "target_sum": kal["pred_next_sum"],
        "kalman": kal,
    }


def _combo_fit(combo: list[int], rule: dict) -> float:
    score = sum(rule["number_score"][x] for x in combo)
    score -= 0.02 * abs(sum(combo) - rule["target_sum"])
    return score


def predict_next_from_rule(draws: np.ndarray, rule: dict | None = None) -> list[int]:
    if rule is None:
        rule = learn_next_rule(draws)
    ranked = sorted(rule["number_score"], key=lambda n: (-rule["number_score"][n], n))
    best = None
    best_fit = -1e18
    for start in range(0, min(20, FRONT_N - FRONT_SELECT + 1)):
        base = sorted(ranked[start : start + FRONT_SELECT])
        for repl in ranked[:28]:
            cand = sorted(set(base[1:] + [repl]))
            if len(cand) != FRONT_SELECT:
                continue
            fit = _combo_fit(cand, rule)
            if fit > best_fit:
                best_fit = fit
                best = cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_grupa7(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | 7/39 | grupa7")
    print()

    print("=== Poisson rates top10 ===")
    print(poisson_rates(draws)[:10])
    print()

    print("=== renewal top overdue ===")
    print(renewal_gaps(draws)["top_overdue"])
    print()

    print("=== Hawkes self-intensity top15 ===")
    print([(n, round(lam, 4), round(exc, 4)) for n, lam, exc, _ in hawkes_self_intensity(draws)[:15]])
    print()

    print("=== Ising/MRF couplings top |J| ===")
    print(ising_pair_couplings(draws))
    print()

    print("=== HMM-2 na sumi ===")
    hmm = hmm2_sum_states(draws)
    print({k: hmm[k] for k in ("pi", "A", "mu", "last_state", "state_counts", "next_state_probs")})
    print()

    print("=== Kalman local level (suma) ===")
    print(kalman_local_level(draws))
    print()

    print("=== pravilo → next (grupa 7) ===")
    rule = learn_next_rule(draws)
    combo = predict_next_from_rule(draws, rule)
    print(
        "rule:",
        {
            "last_draw": rule["last_draw"],
            "target_sum": round(rule["target_sum"], 2),
            "kalman_level": round(rule["kalman"]["last_level"], 2),
        },
    )
    print("next:", combo)


if __name__ == "__main__":
    run_grupa7()


"""
7. Stohastički procesi
HMM, HSMM, Markov random field, Ising, Potts, Hawkes process, Poisson process,
renewal process, state-space models (kalman kao struktura dinamike)
"""



"""
CSV: loto7_4648_k55.csv
Kola: 4648 | seed=39 | 7/39 | grupa7

=== Poisson rates top10 ===
[(8, 0.19685886402753872), (23, 0.19535283993115318), (34, 0.1884681583476764), (26, 0.18739242685025817), (37, 0.18567125645438898), (11, 0.18545611015490535), (32, 0.18502581755593803), (33, 0.18416523235800344), (22, 0.1835197934595525), (29, 0.1835197934595525)]

=== renewal top overdue ===
[(2, 3.026139554979477, 17, 5.617718446601942), (21, 2.855044286022899, 16, 5.6041162227602905), (39, 2.750539956803456, 15, 5.453474676089517), (30, 2.210617177384549, 13, 5.880710659898477), (26, 2.06517047906776, 11, 5.326436781609195), (35, 2.003885171595079, 11, 5.489336492890995), (38, 2.003885171595079, 11, 5.489336492890995), (11, 1.8584070796460175, 10, 5.380952380952381), (25,1.8217221981826048, 10, 5.489311163895487), (19, 1.7601380500431405, 10, 5.681372549019608), (33, 1.6659450097423685, 9, 5.40233918128655), (9, 1.6421939106024614, 9, 5.4804733727810655), (23, 1.36861392541496, 7, 5.114663726571114), (36, 1.1865430235065775, 7, 5.899491094147582), (27, 1.0235370330382207, 6, 5.862025316455696)]

=== Hawkes self-intensity top15 ===
[(1, 3.4586, 3.2878), (3, 3.1462, 2.9672), (13, 2.8802, 2.7012),(12, 2.6047, 2.4296), (18, 2.4623, 2.285), (7, 2.4266, 2.2439), (15, 2.3799, 2.2072), (29, 2.2735, 2.09), (24, 2.1714, 1.99), (37, 2.1587, 1.973), (16, 2.0795, 1.8986), (8, 1.964, 1.7671), (10, 1.9442, 1.7618), (20, 1.9125, 1.7462), (32, 1.8623, 1.6773)]

=== Ising/MRF couplings top |J| ===
[(12, 22, -0.03562307886901329), (8, 39, -0.035575669828626706),(21, 33, -0.034693046834573506), (3, 39, -0.03370042005150359), (32, 34, -0.033641158751024955), (9, 39, -0.033321888494678036), (2, 26, -0.03322466292357549), (24, 37, -0.033157623577403705), (10, 11, -0.032938912340313466), (18, 27, -0.03290631862505141), (4, 30, -0.03214684802105945), (14, 18, -0.03180702150110966), (6,24, -0.03129700393383822), (29, 33, -0.03106773677759726), (2, 38, -0.030973844654650265)]

=== HMM-2 na sumi ===
{'pi': [0.1816842191088488, 0.8183157808911512], 'A': [[0.7786199029714472, 0.22138009702855277], [0.20740150075993477, 0.7925984992400652]], 'mu': [135.64134748722327, 144.9126141371955], 'last_state': 0, 'state_counts': {0: 1564, 1: 3084}, 'next_state_probs': [0.7786199029714472, 0.22138009702855277]}

=== Kalman local level (suma) ===
{'last_level': 111.07400982273208, 'pred_next_sum': 111.07400982273208, 'q': 151.68992364689765, 'r': 605.9333613111734}

=== pravilo → next (grupa 7) ===
rule: {'last_draw': [3, 7, 12, 13, 18, 24, 29], 'target_sum': 111.07, 'kalman_level': 111.07}
next: [2, 9, 11, 19, 25, 26, 35]
"""
