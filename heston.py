import os
os.environ["DDE_BACKEND"] = "pytorch"
import numpy as np
import deepxde as dde
from deepxde.backend import torch
import torch as torch_raw
import matplotlib.pyplot as plt
from scipy import special
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

dde.config.set_default_float("float64")
torch_raw.set_default_dtype(torch_raw.float64)

DATAFILE = "heston_dataset.npz"

ATM_WIDTH   = 20.0
LAMBDA_ARB  = 1e-3
LAMBDA_TS   = 0.0

BRANCH_LAYERS = [7, 128, 128, 128, 128]
TRUNK_LAYERS  = [2, 256, 256, 256, 128]

LR_ADAM     = 2e-4
ADAM_ITERS  = 50000
BATCH_SIZE  = 128

LBFGS_MAXCOR  = 50
LBFGS_MAXITER = 10000

CKPT_DIR = "ckpts"
os.makedirs(CKPT_DIR, exist_ok=True)


def scale_minmax(x, lo, hi):
    return 2.0 * (x - lo) / (hi - lo) - 1.0


def scale_params(P, PRANGE, S0_FIX):
    kappa_lo, kappa_hi = PRANGE["kappa"]
    theta_lo, theta_hi = PRANGE["theta"]
    sigma_lo, sigma_hi = PRANGE["sigma"]
    rho_lo,   rho_hi   = PRANGE["rho"]
    r_lo,     r_hi     = PRANGE["r"]
    v0_lo,    v0_hi    = PRANGE["v0"]
    P_scaled = np.empty_like(P, dtype=np.float64)
    P_scaled[:, 0] = scale_minmax(P[:, 0], kappa_lo, kappa_hi)
    P_scaled[:, 1] = scale_minmax(P[:, 1], theta_lo, theta_hi)
    P_scaled[:, 2] = scale_minmax(P[:, 2], sigma_lo, sigma_hi)
    P_scaled[:, 3] = scale_minmax(P[:, 3], rho_lo,   rho_hi)
    P_scaled[:, 4] = scale_minmax(P[:, 4], r_lo,     r_hi)
    P_scaled[:, 5] = scale_minmax(P[:, 5], v0_lo,    v0_hi)
    P_scaled[:, 6] = (P[:, 6] / S0_FIX) - 1.0
    return P_scaled


def scale_trunk_inputs(KT_all, K_MIN, K_MAX, T_MIN, T_MAX):
    K_scaled = scale_minmax(KT_all[:, 0], K_MIN, K_MAX)
    T_scaled = scale_minmax(KT_all[:, 1], T_MIN, T_MAX)
    return np.stack([K_scaled, T_scaled], axis=1).astype(np.float64)


def scale_prices(C, S0_FIX):
    return (C / S0_FIX).astype(np.float64)


def unscale_prices(C_scaled, S0_FIX):
    return C_scaled * S0_FIX


def build_custom_loss(weights_contract, k_slices, T_GRID, lambda_arb, lambda_ts, device):
    maturity_weight_per_contract = []
    for t_i, (start_idx, end_idx) in enumerate(k_slices):
        Tval = T_GRID[t_i]
        wt_T = 1.0 / np.sqrt(Tval)
        block_len = end_idx - start_idx
        maturity_weight_per_contract.append(
            np.full(block_len, wt_T, dtype=np.float64)
        )
    maturity_weight_per_contract = np.concatenate(maturity_weight_per_contract)

    total_weights = weights_contract * maturity_weight_per_contract
    total_weights = total_weights / np.mean(total_weights)

    w_tensor = torch.tensor(total_weights, dtype=torch.float64, device=device)

    def arbitrage_penalty(y_pred):
        penalties = []
        for (s, e) in k_slices:
            y_slice = y_pred[:, s:e]
            diff1 = y_slice[:, 1:] - y_slice[:, :-1]
            pen_mono = torch.relu(diff1)
            diff2 = y_slice[:, 2:] - 2.0 * y_slice[:, 1:-1] + y_slice[:, :-2]
            pen_convex = torch.relu(-diff2)
            penalties.append(pen_mono.mean() + pen_convex.mean())
        if len(penalties) == 0:
            return torch.tensor(0.0, dtype=torch.float64, device=device)
        return torch.stack(penalties).mean()

    def term_structure_penalty(y_pred):
        if lambda_ts == 0.0:
            return torch.tensor(0.0, dtype=torch.float64, device=device)
        penalties = []
        n_T = len(k_slices)
        for t_i in range(n_T - 1):
            s0, e0 = k_slices[t_i]
            s1, e1 = k_slices[t_i + 1]
            C0 = y_pred[:, s0:e0]
            C1 = y_pred[:, s1:e1]
            diff_t = torch.abs(C1 - C0).mean()
            penalties.append(diff_t)
        if len(penalties) == 0:
            return torch.tensor(0.0, dtype=torch.float64, device=device)
        return torch.stack(penalties).mean()

    def custom_loss(y_pred, y_true):
        diff2 = (y_pred - y_true) ** 2
        mse_term = torch.mean(diff2 * w_tensor)
        arb_term = arbitrage_penalty(y_pred)
        ts_term = term_structure_penalty(y_pred)
        return mse_term + lambda_arb * arb_term + lambda_ts * ts_term

    return custom_loss


def main():
    LOADED = np.load(DATAFILE, allow_pickle=True)

    P_all     = LOADED["P_all"]
    KT_all    = LOADED["KT_all"]
    Y_all     = LOADED["Y_all"]
    k_slices  = LOADED["k_slices"]
    K_GRID    = LOADED["K_GRID"]
    T_GRID    = LOADED["T_GRID"]
    S0_FIX    = float(LOADED["S0_FIX"])

    PRANGE = {
        "kappa": tuple(LOADED["PRANGE_kappa"]),
        "theta": tuple(LOADED["PRANGE_theta"]),
        "sigma": tuple(LOADED["PRANGE_sigma"]),
        "rho":   tuple(LOADED["PRANGE_rho"]),
        "r":     tuple(LOADED["PRANGE_r"]),
        "v0":    tuple(LOADED["PRANGE_v0"]),
    }

    K_MIN, K_MAX = np.min(K_GRID), np.max(K_GRID)
    T_MIN, T_MAX = np.min(T_GRID), np.max(T_GRID)

    device = "cuda" if torch_raw.cuda.is_available() else "cpu"
    print(f"Using device: {device}, dtype: {torch_raw.get_default_dtype()}")

    n_param = P_all.shape[0]
    rng = np.random.default_rng(42)
    idx = np.arange(n_param)
    rng.shuffle(idx)
    split = int(0.9 * n_param)
    train_idx, test_idx = idx[:split], idx[split:]

    P_train = P_all[train_idx]
    P_test  = P_all[test_idx]

    Y_train = Y_all[train_idx]
    Y_test  = Y_all[test_idx]

    P_train_scaled = scale_params(P_train, PRANGE, S0_FIX)
    P_test_scaled  = scale_params(P_test,  PRANGE, S0_FIX)
    KT_scaled      = scale_trunk_inputs(KT_all, K_MIN, K_MAX, T_MIN, T_MAX)
    Y_train_scaled = scale_prices(Y_train, S0_FIX)
    Y_test_scaled  = scale_prices(Y_test,  S0_FIX)

    print(" P_train_scaled:", P_train_scaled.shape, P_train_scaled.dtype)
    print(" KT_scaled:     ", KT_scaled.shape,      KT_scaled.dtype)
    print(" Y_train_scaled:", Y_train_scaled.shape, Y_train_scaled.dtype)

    strike_dist = (KT_all[:, 0] - S0_FIX) / ATM_WIDTH
    strike_w = np.exp(-0.5 * strike_dist**2).astype(np.float64)
    weights_contract = strike_w

    data = dde.data.TripleCartesianProd(
        X_train=(P_train_scaled.astype(np.float64), KT_scaled.astype(np.float64)),
        y_train=Y_train_scaled.astype(np.float64),
        X_test=(P_test_scaled.astype(np.float64), KT_scaled.astype(np.float64)),
        y_test=Y_test_scaled.astype(np.float64),
    )

    net = dde.nn.pytorch.DeepONetCartesianProd(
        layer_sizes_branch=BRANCH_LAYERS,
        layer_sizes_trunk=TRUNK_LAYERS,
        activation="gelu",
        kernel_initializer="He uniform",
    )
    model = dde.Model(data, net)

    custom_loss_fn = build_custom_loss(
        weights_contract=weights_contract,
        k_slices=[(int(s), int(e)) for (s, e) in k_slices],
        T_GRID=T_GRID,
        lambda_arb=LAMBDA_ARB,
        lambda_ts=LAMBDA_TS,
        device=device,
    )

    model.compile(
        optimizer="adam",
        lr=LR_ADAM,
        loss=custom_loss_fn,
    )

    ckpt_cb = dde.callbacks.ModelCheckpoint(
        os.path.join(CKPT_DIR, "model_adam_best.ckpt"),
        save_better_only=True,
        period=1000,
    )

    losshistory_adam, train_state_adam = model.train(
        iterations=ADAM_ITERS,
        batch_size=BATCH_SIZE,
        display_every=200,
        callbacks=[ckpt_cb],
    )

    adam_train_loss = np.array(losshistory_adam.loss_train, dtype=np.float64)
    adam_test_loss  = np.array(losshistory_adam.loss_test,  dtype=np.float64)

    dde.optimizers.set_LBFGS_options(maxcor=LBFGS_MAXCOR, maxiter=LBFGS_MAXITER)
    model.compile("L-BFGS", loss=custom_loss_fn)

    losshistory_lbfgs, train_state_lbfgs = model.train()

    lbfgs_train_loss = np.array(losshistory_lbfgs.loss_train, dtype=np.float64)
    lbfgs_test_loss  = np.array(losshistory_lbfgs.loss_test,  dtype=np.float64)

    np.savez_compressed(
        "training_history.npz",
        adam_train_loss   = adam_train_loss,
        adam_test_loss    = adam_test_loss,
        lbfgs_train_loss  = lbfgs_train_loss,
        lbfgs_test_loss   = lbfgs_test_loss,
    )

    torch_raw.save(net.state_dict(), os.path.join(CKPT_DIR, "deeponet_weights_final.pth"))

if __name__ == "__main__":
    main()
