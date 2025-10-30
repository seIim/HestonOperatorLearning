import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os

from src.model import DeepONet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DTYPE = torch.float64
torch.set_default_dtype(DTYPE)

SEED = 12345
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PRANGE = {
    "kappa": (0.5, 3.0),
    "theta": (0.01, 0.20),
    "sigma": (0.1, 1.0),
    "rho":   (-0.95, -0.05),
    "r":     (0.0, 0.08),
}
K_RANGE = (50.0, 150.0)

S_MIN, S_MAX     = 0, 200.0
V_MIN, V_MAX     = 0, 0.8
TAU_MIN, TAU_MAX = 0.0, 1.0

MU_MIN = torch.tensor(
    [
        PRANGE["kappa"][0],
        PRANGE["theta"][0],
        PRANGE["sigma"][0],
        PRANGE["rho"][0],
        PRANGE["r"][0],
        K_RANGE[0],
    ],
    dtype=DTYPE,
    device=device,
)
MU_MAX = torch.tensor(
    [
        PRANGE["kappa"][1],
        PRANGE["theta"][1],
        PRANGE["sigma"][1],
        PRANGE["rho"][1],
        PRANGE["r"][1],
        K_RANGE[1],
    ],
    dtype=DTYPE,
    device=device,
)

def scale_mu(mu: torch.Tensor) -> torch.Tensor:
    z = (mu - MU_MIN) / (MU_MAX - MU_MIN)
    return 2.0 * z - 1.0

def unscale_mu(mu_scaled: torch.Tensor) -> torch.Tensor:
    z = 0.5 * (mu_scaled + 1.0)
    return z * (MU_MAX - MU_MIN) + MU_MIN

X_MIN = torch.tensor(
    [0.0, V_MIN, TAU_MIN],
    dtype=DTYPE, device=device,
)
X_MAX = torch.tensor(
    [S_MAX, V_MAX, TAU_MAX],
    dtype=DTYPE, device=device,
)

def scale_x(x: torch.Tensor) -> torch.Tensor:
    z = (x - X_MIN) / (X_MAX - X_MIN)
    return 2.0 * z - 1.0

def unscale_x(x_scaled: torch.Tensor) -> torch.Tensor:
    z = 0.5 * (x_scaled + 1.0)
    return z * (X_MAX - X_MIN) + X_MIN

MU_ENGINE = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=SEED)
X_ENGINE = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=SEED)

def sobol_draw(engine, n, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    u = engine.draw(n).to(device=device, dtype=DTYPE)
    return lo + u * (hi - lo)

def sample_params(batch_size):
    return sobol_draw(MU_ENGINE, batch_size, MU_MIN, MU_MAX)

def sample_collocation_points(batch_size):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    return sobol_draw(X_ENGINE, batch_size, lo, hi)

def sample_terminal_points(batch_size):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    x = sobol_draw(X_ENGINE, batch_size, lo, hi)
    x[:, 2] = 0.0
    return x

def sample_S0_boundary_points(batch_size):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    x = sobol_draw(X_ENGINE, batch_size, lo, hi)
    x[:, 0] = 0.0
    return x

def sample_Smax_boundary_points(batch_size):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    x = sobol_draw(X_ENGINE, batch_size, lo, hi)
    x[:, 0] = S_MAX
    return x

def heston_residual(model, mu_batch, x_batch):
    x_batch = x_batch.detach().requires_grad_(True)
    mu_batch = mu_batch.detach()
    V = model(scale_mu(mu_batch), scale_x(x_batch))
    S = x_batch[:, 0:1]
    v = x_batch[:, 1:2].clamp_min(1e-12)
    dV_dX = torch.autograd.grad(V, x_batch, grad_outputs=torch.ones_like(V), create_graph=True)[0]
    V_S, V_v, V_tau = dV_dX[:, 0:1], dV_dX[:, 1:2], dV_dX[:, 2:3]
    dV_S = torch.autograd.grad(V_S, x_batch, grad_outputs=torch.ones_like(V_S), create_graph=True)[0]
    V_SS, V_Sv = dV_S[:, 0:1], dV_S[:, 1:2]
    dV_v = torch.autograd.grad(V_v, x_batch, grad_outputs=torch.ones_like(V_v), create_graph=True)[0]
    V_vv = dV_v[:, 1:2]
    kappa = mu_batch[:, 0:1]
    theta = mu_batch[:, 1:2]
    sigma = mu_batch[:, 2:3]
    rho   = mu_batch[:, 3:4]
    r     = mu_batch[:, 4:5]
    term_diff_S = 0.5 * v * (S**2) * V_SS
    term_cross  = rho * sigma * S * torch.sqrt(v) * V_Sv
    term_diff_v = 0.5 * (sigma**2) * v * V_vv
    term_drift_S = r * S * V_S
    term_drift_v = kappa * (theta - v) * V_v
    term_react = -r * V
    rhs = term_diff_S + term_cross + term_diff_v + term_drift_S + term_drift_v + term_react
    return V_tau - rhs

def loss_terminal(model, mu_batch, x_term):
    S = x_term[:, 0:1]
    K = mu_batch[:, 5:6]
    V_pred = model(scale_mu(mu_batch), scale_x(x_term))
    V_true = torch.clamp(S - K, min=0.0)
    return torch.mean((V_pred - V_true)**2)

def loss_S0_boundary(model, mu_batch, x_S0):
    V_pred = model(scale_mu(mu_batch), scale_x(x_S0))
    return torch.mean(V_pred**2)

def loss_Smax_boundary(model, mu_batch, x_Smax):
    S = x_Smax[:, 0:1]
    tau = x_Smax[:, 2:3]
    K = mu_batch[:, 5:6]
    r = mu_batch[:, 4:5]
    V_pred = model(scale_mu(mu_batch), scale_x(x_Smax))
    V_asym = S - K * torch.exp(-r * tau)
    return torch.mean((V_pred - V_asym)**2)

def save_checkpoint(model, optimizer, step, history, ckpt_path):
    state = {
        "step": step,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "history": history,
    }
    torch.save(state, ckpt_path)

def train_pi_deeponet(
    epochs=2000,
    batch_collocation=2048,
    batch_bc=512,
    lr=1e-4,
    print_every=200,
    ckpt_every=1000,
    ckpt_dir="checkpoints",
    history_out="training_history_pi_deeponet.npz",
    lbfgs_outer_iters=100,
    lbfgs_max_iter=5000,
):

    os.makedirs(ckpt_dir, exist_ok=True)

    model = DeepONet(branch_in=6, trunk_in=3, latent_dim=256).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    hist_steps = []
    hist_total = []
    hist_phys  = []
    hist_term  = []
    hist_s0    = []
    hist_smax  = []
    phase_hist = []

    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        mu_colloc = sample_params(batch_collocation)
        mu_bc     = sample_params(batch_bc)

        x_colloc  = sample_collocation_points(batch_collocation)
        x_term    = sample_terminal_points(batch_bc)
        x_S0      = sample_S0_boundary_points(batch_bc)
        x_Smax    = sample_Smax_boundary_points(batch_bc)

        R = heston_residual(model, mu_colloc, x_colloc)
        loss_phys = torch.mean(R**2)

        l_term = loss_terminal(model, mu_bc, x_term)
        l_s0   = loss_S0_boundary(model, mu_bc, x_S0)
        l_smax = loss_Smax_boundary(model, mu_bc, x_Smax)

        loss = (
            1.0 * loss_phys +
            1.0 * l_term     +
            0.1 * l_s0       +
            0.1 * l_smax
        )

        loss.backward()
        optimizer.step()
        global_step += 1

        if ep % print_every == 0:
            print(
                f"[ADAM ep {ep}/{epochs}] "
                f"step={global_step} "
                f"loss_total={loss.item():.4e}  "
                f"phys={loss_phys.item():.4e}  "
                f"term={l_term.item():.4e}  "
                f"S0={l_s0.item():.4e}  "
                f"Smax={l_smax.item():.4e}"
            )

            hist_steps.append(global_step)
            hist_total.append(loss.item())
            hist_phys.append(loss_phys.item())
            hist_term.append(l_term.item())
            hist_s0.append(l_s0.item())
            hist_smax.append(l_smax.item())
            phase_hist.append("adam")

        if ep % ckpt_every == 0:
            ckpt_path = os.path.join(
                ckpt_dir, f"pi_deeponet_step{global_step}_adam.pth"
            )
            history_dict = {
                "steps": np.array(hist_steps, dtype=np.int64),
                "phase": np.array(phase_hist),
                "loss_total": np.array(hist_total, dtype=np.float64),
                "loss_phys":  np.array(hist_phys,  dtype=np.float64),
                "loss_term":  np.array(hist_term,  dtype=np.float64),
                "loss_s0":    np.array(hist_s0,    dtype=np.float64),
                "loss_smax":  np.array(hist_smax,  dtype=np.float64),
            }
            save_checkpoint(model, optimizer, global_step, history_dict, ckpt_path)
            print(f"Checkpoint saved: {ckpt_path}")

    mu_colloc_big = sample_params(8192)
    mu_bc_big     = sample_params(2048)

    x_colloc_big  = sample_collocation_points(8192)
    x_term_big    = sample_terminal_points(2048)
    x_S0_big      = sample_S0_boundary_points(2048)
    x_Smax_big    = sample_Smax_boundary_points(2048)

    mu_colloc_big = mu_colloc_big.to(device)
    mu_bc_big     = mu_bc_big.to(device)
    x_colloc_big  = x_colloc_big.to(device)
    x_term_big    = x_term_big.to(device)
    x_S0_big      = x_S0_big.to(device)
    x_Smax_big    = x_Smax_big.to(device)

    lbfgs = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=lbfgs_max_iter,
        max_eval=None,
        tolerance_grad=1e-12,
        tolerance_change=1e-12,
        history_size=100,
        line_search_fn="strong_wolfe",
    )

    def lbfgs_closure():
        lbfgs.zero_grad(set_to_none=True)

        R_big = heston_residual(model, mu_colloc_big, x_colloc_big)
        loss_phys_big = torch.mean(R_big**2)

        l_term_big = loss_terminal(model, mu_bc_big, x_term_big)
        l_s0_big   = loss_S0_boundary(model, mu_bc_big, x_S0_big)
        l_smax_big = loss_Smax_boundary(model, mu_bc_big, x_Smax_big)

        loss_total_big = (
            1.0 * loss_phys_big +
            1.0 * l_term_big     +
            0.1 * l_s0_big       +
            0.1 * l_smax_big
        )

        loss_total_big.backward()
        return loss_total_big

    for outer in range(lbfgs_outer_iters):
        loss_after = lbfgs.step(lbfgs_closure)

        R_big = heston_residual(model, mu_colloc_big, x_colloc_big)
        loss_phys_big = torch.mean(R_big**2)

        l_term_big = loss_terminal(model, mu_bc_big, x_term_big)
        l_s0_big   = loss_S0_boundary(model, mu_bc_big, x_S0_big)
        l_smax_big = loss_Smax_boundary(model, mu_bc_big, x_Smax_big)

        total_big = (
            1.0 * loss_phys_big +
            1.0 * l_term_big     +
            0.1 * l_s0_big       +
            0.1 * l_smax_big
        )

        global_step += 1

        print(
            f"[LBFGS outer {outer+1}/{lbfgs_outer_iters}] "
            f"step={global_step} "
            f"loss_total={total_big.item():.4e}  "
            f"phys={loss_phys_big.item():.4e}  "
            f"term={l_term_big.item():.4e}  "
            f"S0={l_s0_big.item():.4e}  "
            f"Smax={l_smax_big.item():.4e}"
        )

        hist_steps.append(global_step)
        hist_total.append(total_big.item())
        hist_phys.append(loss_phys_big.item())
        hist_term.append(l_term_big.item())
        hist_s0.append(l_s0_big.item())
        hist_smax.append(l_smax_big.item())
        phase_hist.append("lbfgs")

        ckpt_path = os.path.join(
            ckpt_dir,
            f"pi_deeponet_step{global_step}_lbfgs_outer{outer+1}.pth",
        )
        history_dict = {
            "steps": np.array(hist_steps, dtype=np.int64),
            "phase": np.array(phase_hist),
            "loss_total": np.array(hist_total, dtype=np.float64),
            "loss_phys":  np.array(hist_phys,  dtype=np.float64),
            "loss_term":  np.array(hist_term,  dtype=np.float64),
            "loss_s0":    np.array(hist_s0,    dtype=np.float64),
            "loss_smax":  np.array(hist_smax,  dtype=np.float64),
        }
        save_checkpoint(model, lbfgs, global_step, history_dict, ckpt_path)
        print(f"LBFGS checkpoint saved: {ckpt_path}")

    final_history = {
        "steps":      np.array(hist_steps, dtype=np.int64),
        "phase":      np.array(phase_hist),
        "loss_total": np.array(hist_total, dtype=np.float64),
        "loss_phys":  np.array(hist_phys,  dtype=np.float64),
        "loss_term":  np.array(hist_term,  dtype=np.float64),
        "loss_s0":    np.array(hist_s0,    dtype=np.float64),
        "loss_smax":  np.array(hist_smax,  dtype=np.float64),
    }
    np.savez_compressed(history_out, **final_history)

    torch.save(model.state_dict(), "pi_deeponet_heston_final_weights.pth")

    return model, final_history

if __name__ == "__main__":
    model, hist = train_pi_deeponet(
        epochs=50000,
        batch_collocation=2048,
        batch_bc=512,
        lr=1e-4,
        print_every=1000,
        ckpt_every=10000,
        ckpt_dir="checkpoints",
        history_out="training_history_pi_deeponet.npz",
        lbfgs_outer_iters=150,
        lbfgs_max_iter=500,
    )
