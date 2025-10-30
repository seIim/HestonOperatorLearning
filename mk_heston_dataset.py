import os
os.environ["DDE_BACKEND"] = "pytorch"

import numpy as np
import QuantLib as ql
from tqdm import tqdm

PRANGE = {
    "kappa": (0.5, 3.0),
    "theta": (0.01, 0.20),
    "sigma": (0.1, 1.0),
    "rho":   (-0.95, -0.05),
    "r":     (0.0, 0.08),
    "v0":    (0.01, 0.40),
}

S0_FIX   = 100.0
OUTFILE  = "data/heston_dataset.npz"
ENFORCE_FELLER = True

N_PARAM   = 4000
N_STRIKE  = 64
N_T       = 6

K_MIN, K_MAX = 50.0, 150.0
K_GRID = np.linspace(K_MIN, K_MAX, N_STRIKE, dtype=np.float64)
T_MIN, T_MAX = 0.25, 2.00
T_GRID = np.linspace(T_MIN, T_MAX, N_T, dtype=np.float64)


def heston_call_price_quantlib(S0, K, T, r, kappa, theta, sigma, rho, v0):
    S0    = float(S0)
    K     = float(K)
    T     = float(T)
    r     = float(r)
    kappa = float(kappa)
    theta = float(theta)
    sigma = float(sigma)
    rho   = float(rho)
    v0    = float(v0)

    day_count = ql.Actual365Fixed()
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    maturity_date = today + int(T * 365)

    r_ts = ql.YieldTermStructureHandle(
        ql.FlatForward(today, r, day_count)
    )
    q_ts = ql.YieldTermStructureHandle(
        ql.FlatForward(today, 0.0, day_count)
    )
    spot_handle = ql.QuoteHandle(ql.SimpleQuote(S0))

    heston_process = ql.HestonProcess(
        r_ts,
        q_ts,
        spot_handle,
        v0,
        kappa,
        theta,
        sigma,
        rho,
    )
    heston_model = ql.HestonModel(heston_process)
    payoff   = ql.PlainVanillaPayoff(ql.Option.Call, K)
    exercise = ql.EuropeanExercise(maturity_date)
    european_option = ql.VanillaOption(payoff, exercise)
    engine = ql.AnalyticHestonEngine(heston_model)
    european_option.setPricingEngine(engine)
    return european_option.NPV()

def sample_param_vectors(
    n,
    S0=S0_FIX,
    enforce_feller=ENFORCE_FELLER,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng(0)

    out = []
    while len(out) < n:
        kappa = rng.uniform(*PRANGE["kappa"])
        theta = rng.uniform(*PRANGE["theta"])
        sigma = rng.uniform(*PRANGE["sigma"])
        rho   = rng.uniform(*PRANGE["rho"])
        r     = rng.uniform(*PRANGE["r"])
        v0    = rng.uniform(*PRANGE["v0"])

        if enforce_feller and (2.0 * kappa * theta <= sigma * sigma):
            continue

        out.append([kappa, theta, sigma, rho, r, v0, S0])
    return np.array(out, dtype=np.float64)


def generate_dataset(n_param, K_grid, T_grid):
    P_all = sample_param_vectors(n_param)
    n_param = P_all.shape[0]

    KT_list = []
    k_slices = []
    start = 0
    for T in T_grid:
        for K in K_grid:
            KT_list.append([K, T])
        end = start + len(K_grid)
        k_slices.append((start, end))
        start = end
    KT_all = np.array(KT_list, dtype=np.float64)
    n_contract = KT_all.shape[0]

    Y_all = np.zeros((n_param, n_contract), dtype=np.float64)

    total_evals = n_param * n_contract
    pbar = tqdm(total=total_evals, desc="Pricing Heston grid")

    for i in range(n_param):
        kappa, theta, sigma, rho, r, v0, S0 = P_all[i]
        idx_ct = 0
        for T in T_grid:
            for K in K_grid:
                price = heston_call_price_quantlib(
                    S0=S0,
                    K=K,
                    T=T,
                    r=r,
                    kappa=kappa,
                    theta=theta,
                    sigma=sigma,
                    rho=rho,
                    v0=v0,
                )
                Y_all[i, idx_ct] = price
                idx_ct += 1
                pbar.update(1)
    pbar.close()

    return P_all, KT_all, Y_all, np.array(k_slices, dtype=np.int32)


def main():
    P_all, KT_all, Y_all, k_slices = generate_dataset(
        N_PARAM, K_GRID, T_GRID
    )
    np.savez_compressed(
        OUTFILE,
        P_all=P_all,
        KT_all=KT_all,
        Y_all=Y_all,
        k_slices=k_slices,
        K_GRID=K_GRID,
        T_GRID=T_GRID,
        PRANGE_kappa=PRANGE["kappa"],
        PRANGE_theta=PRANGE["theta"],
        PRANGE_sigma=PRANGE["sigma"],
        PRANGE_rho=PRANGE["rho"],
        PRANGE_r=PRANGE["r"],
        PRANGE_v0=PRANGE["v0"],
        S0_FIX=S0_FIX,
    )

if __name__ == "__main__":
    main()
