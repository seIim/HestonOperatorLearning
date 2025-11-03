import torch

DTYPE = torch.float64
torch.set_default_dtype(DTYPE)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

#MU_ENGINE = torch.quasirandom.SobolEngine(dimension=6, scramble=True, seed=SEED)
#X_ENGINE = torch.quasirandom.SobolEngine(dimension=3, scramble=True, seed=SEED)

def sobol_draw(engine, n, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    u = engine.draw(n).to(device=device, dtype=DTYPE)
    return lo + u * (hi - lo)

def sample_params(batch_size, engine=None):
    return sobol_draw(engine, batch_size, MU_MIN, MU_MAX)

def sample_collocation_points(batch_size, engine=None):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    return sobol_draw(engine, batch_size, lo, hi)

def sample_terminal_points(batch_size, engine=None):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    x = sobol_draw(engine, batch_size, lo, hi)
    x[:, 2] = 0.0
    return x

def sample_S0_boundary_points(batch_size, engine=None):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    x = sobol_draw(engine, batch_size, lo, hi)
    x[:, 0] = 0.0
    return x

def sample_Smax_boundary_points(batch_size, engine=None):
    lo = torch.tensor([S_MIN, V_MIN, TAU_MIN], dtype=DTYPE, device=device)
    hi = torch.tensor([S_MAX, V_MAX, TAU_MAX], dtype=DTYPE, device=device)
    x = sobol_draw(engine, batch_size, lo, hi)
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
    dV_S  = torch.autograd.grad(V_S, x_batch, grad_outputs=torch.ones_like(V_S), create_graph=True)[0]
    V_SS, V_Sv = dV_S[:, 0:1], dV_S[:, 1:2]
    dV_v  = torch.autograd.grad(V_v, x_batch, grad_outputs=torch.ones_like(V_v), create_graph=True)[0]
    V_vv  = dV_v[:, 1:2]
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

@torch.compile
def loss_terminal(model, mu_batch, x_term):
    S = x_term[:, 0:1]
    K = mu_batch[:, 5:6]
    V_pred = model(scale_mu(mu_batch), scale_x(x_term))
    V_true = torch.clamp(S - K, min=0.0)
    return torch.mean((V_pred - V_true)**2)

@torch.compile
def loss_S0_boundary(model, mu_batch, x_S0):
    V_pred = model(scale_mu(mu_batch), scale_x(x_S0))
    return torch.mean(V_pred**2)

@torch.compile
def loss_Smax_boundary(model, mu_batch, x_Smax):
    S = x_Smax[:, 0:1]
    tau = x_Smax[:, 2:3]
    K = mu_batch[:, 5:6]
    r = mu_batch[:, 4:5]
    V_pred = model(scale_mu(mu_batch), scale_x(x_Smax))
    V_asym = S - K * torch.exp(-r * tau)
    return torch.mean((V_pred - V_asym)**2)

def sample_pde(batch_collocation, batch_bc, MU_ENGINE, X_ENGINE):
    mu_colloc = sample_params(batch_collocation, engine=MU_ENGINE)
    mu_bc     = sample_params(batch_bc, engine=MU_ENGINE)
    x_colloc  = sample_collocation_points(batch_collocation, engine=X_ENGINE)
    x_term    = sample_terminal_points(batch_bc, engine=X_ENGINE)
    x_S0      = sample_S0_boundary_points(batch_bc, engine=X_ENGINE)
    x_Smax    = sample_Smax_boundary_points(batch_bc, engine=X_ENGINE)
    return mu_colloc, mu_bc, x_colloc, x_term, x_S0, x_Smax

def train_step(model, mu_colloc, x_colloc, mu_bc, x_term, x_S0, x_Smax):
    pde_residual = heston_residual(model, mu_colloc, x_colloc)
    loss_phys = torch.mean(pde_residual**2)
    l_term = loss_terminal(model, mu_bc, x_term)
    l_s0   = loss_S0_boundary(model, mu_bc, x_S0)
    l_smax = loss_Smax_boundary(model, mu_bc, x_Smax)

    loss = (
        1.0 * loss_phys +
        1.0 * l_term     +
        0.1 * l_s0       +
        0.1 * l_smax
    )

    return loss, loss_phys, l_term, l_s0, l_smax
