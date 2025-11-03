import torch.optim as optim
import numpy as np
import torch
import os

from src.model import DeepONet
from src.pde import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

DTYPE = torch.float64
torch.set_default_dtype(DTYPE)

SEED = 12345
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

MU_ENGINE = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=SEED)
X_ENGINE  = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=SEED)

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
    ckpt_dir="checkpoints/pi_deeponet",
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
        mu_colloc, mu_bc, x_colloc, x_term, x_S0, x_Smax = sample_pde(batch_collocation, batch_bc, MU_ENGINE, X_ENGINE)
        loss, loss_phys, l_term, l_s0, l_smax = train_step(model, mu_colloc, x_colloc, mu_bc, x_term, x_S0, x_Smax)
        loss.backward()
        optimizer.step()
        global_step += 1

        if ep % print_every == 0:
            print(
                f"[ADAM ep {ep:05d}] "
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
                ckpt_dir, f"step_{global_step}_adam.pth"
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
        history_size=50,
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
            1.0 * l_term_big    +
            0.1 * l_s0_big      +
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
            1.0 * l_term_big    +
            0.1 * l_s0_big      +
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
            f"step_{global_step}_lbfgs.pth",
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
        ckpt_dir="checkpoints/pideeponet",
        history_out="training_history_pi_deeponet.npz",
        lbfgs_outer_iters=150,
        lbfgs_max_iter=500,
    )
