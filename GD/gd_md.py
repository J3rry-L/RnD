import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
import numpy as np
import os
import random

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed: int = 42) -> None:
    """Sets the random seed for full reproducibility across CPU and GPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed) # set seed for all GPUs if using multi-GPU
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Configure CuDNN and native kernels for deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

    print(f"Random seed set as {seed}")

set_seed(42)

########################################
# Bidder Network
########################################

class BidderNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
            nn.Softplus(),
        )

    def forward(self, v):
        return self.net(v)

########################################
# Perturbation Network
########################################

class PerturbationNet(nn.Module):
    def __init__(self, n_bidders, hidden=64, delta=0.1):
        super().__init__()
        self.delta = delta
        self.net = nn.Sequential(
            nn.Linear(n_bidders, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_bidders)
        )

    def forward(self, bids):
        z = self.net(bids)
        eps_hat = self.delta * torch.tanh(z)
        eps = eps_hat - eps_hat.mean(dim=1, keepdim=True)
        return eps

########################################
# Probability Projection
########################################

def project_simplex(p):
    # Add 1e-15 to each element to ensure sum > 0 and improve stability
    p = torch.clamp(p, 0.0, 1.0) + 1e-15
    return p / p.sum(dim=1, keepdim=True)

########################################
# Allocation Rule
########################################

def compute_probabilities(bids, mech):
    # Add 1e-15 to each bid and then normalize
    bids_stable = bids + 1e-15
    base = bids_stable / bids_stable.sum(dim=1, keepdim=True)

    if mech is None:
        raw = base
    else:
        raw = base + mech(bids)

    return project_simplex(raw)

########################################
# Utility
########################################

def utilities(vals, bids, probs):
    return probs * vals - bids

########################################
# Regret Computation
########################################

def compute_regret(vals, bids, mech, steps=10, lr=0.1):
    batch, n = bids.shape
    regrets = []

    for i in range(n):
        b_dev = bids[:, i].clone().detach().requires_grad_(True)

        for _ in range(steps):
            dev_bids = bids.clone().detach()
            dev_bids[:, i] = b_dev
            probs = compute_probabilities(dev_bids, mech)
            util = probs[:, i] * vals[:, i] - b_dev
            grad = torch.autograd.grad(util.sum(), b_dev)[0]
            b_dev = (b_dev + lr * grad).clamp(min=0).detach().requires_grad_(True)

        dev_bids = bids.clone().detach()
        dev_bids[:, i] = b_dev
        probs_dev = compute_probabilities(dev_bids, mech)
        util_dev = probs_dev[:, i] * vals[:, i] - b_dev
        probs_true = compute_probabilities(bids, mech)
        util_true = probs_true[:, i] * vals[:, i] - bids[:, i]
        regret = torch.clamp(util_dev - util_true, min=0)
        regrets.append(regret)

    regrets = torch.stack(regrets, dim=1)
    return regrets

########################################
# Training
########################################

def train_model(
        n_bidders=2,
        batch_size=256,
        iterations=5000,
        lr=1e-3,
        rho_ic=1,
        rho_ir=1,
        use_mechanism=True,
):

    lambda_ic_vec = torch.zeros(n_bidders, device=device)
    lambda_ir_vec = torch.zeros(n_bidders, device=device)

    bidder = BidderNet().to(device)
    mech = PerturbationNet(n_bidders).to(device) if use_mechanism else None
    params = list(bidder.parameters())

    if mech is not None:
        params += list(mech.parameters())

    opt = optim.Adam(params, lr=lr)
    welfare_hist = []
    regret_hist = []

    for it in range(iterations):
        vals = torch.rand(batch_size, n_bidders, device=device)
        bids = bidder(vals.unsqueeze(-1)).squeeze(-1)
        probs = compute_probabilities(bids, mech)
        utils = utilities(vals, bids, probs)
        welfare = utils.sum(dim=1).mean()
        regrets = compute_regret(vals, bids, mech)
        regret_loss = regrets.mean()

        mean_regret = regrets.mean(dim=0)
        mean_utils = utils.mean(dim=0)
        ir_violation = torch.clamp(-mean_utils, min=0)
        # Augmented Lagrangian terms
        ic_term = (lambda_ic_vec * mean_regret).sum() + 0.5 * rho_ic * (mean_regret ** 2).sum()
        ir_term = (lambda_ir_vec * ir_violation).sum() + 0.5 * rho_ir * (ir_violation ** 2).sum()

        loss = -welfare + ic_term + ir_term

        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
          lambda_ic_vec += rho_ic * mean_regret
          lambda_ir_vec += rho_ir * ir_violation

        welfare_hist.append(welfare.item())
        regret_hist.append(regret_loss.item())

        if it % 500 == 0:
            print(it, welfare.item(), regret_loss.item())

    return bidder, mech, welfare_hist, regret_hist

########################################
# Run Experiments
########################################

print("Training with perturbation")
bidder_pert, mech, welfare_p, regret_p = train_model(rho_ic=1, rho_ir=1, use_mechanism=True)

print("Training baseline")
bidder_base, _, welfare_b, regret_b = train_model(rho_ic=1, rho_ir=1, use_mechanism=False)

welfare_p_ = pd.Series(welfare_p)
welfare_b_ = pd.Series(welfare_b)
welfare_p_ma = welfare_p_.rolling(window=100).mean()
welfare_b_ma = welfare_b_.rolling(window=100).mean()
start_idx = 150
x_axis = np.arange(start_idx, len(welfare_p))

plt.figure(figsize=(10, 6))
plt.plot(x_axis, welfare_p_[start_idx:], label="Perturbed", alpha=0.3, color='tab:blue')
plt.plot(x_axis, welfare_b_[start_idx:], label="Baseline", alpha=0.3, color='tab:orange')
plt.plot(x_axis, welfare_p_ma[start_idx:], linestyle='--', color='tab:blue', label="Perturbed (MA)")
plt.plot(x_axis, welfare_b_ma[start_idx:], linestyle='--', color='tab:orange', label="Baseline (MA)")

plt.title("Total Social Welfare During Training")
plt.xlabel("Iteration")
plt.ylabel("Welfare")
plt.legend()
plt.savefig("training_welfare.png")
plt.show()

########################################
# Plot Regret
########################################

plt.figure()
start_idx = 0
end_idx = 5000
x_axis = np.arange(start_idx, end_idx)

regret_p_ = pd.Series(regret_p)
regret_b_ = pd.Series(regret_b)
regret_p_ma = regret_p_.rolling(window=500).mean()
regret_b_ma = regret_b_.rolling(window=500).mean()

plt.plot(x_axis, regret_p_ma[start_idx:end_idx], label="Perturbed")
plt.plot(x_axis, regret_b_ma[start_idx:end_idx], label="Baseline")
plt.yscale('symlog', linthresh=10**-12)
plt.title("Training Regret (MA)")
plt.xlabel("Iteration")
plt.ylabel("Log Regret")
plt.legend()
plt.savefig("training_regret.png")
plt.show()

########################################
# Plot Learned Bidding Functions
########################################

v_grid = torch.linspace(0,1,200).unsqueeze(1).to(device)

with torch.no_grad():
    b_pert = bidder_pert(v_grid).cpu()
    b_base = bidder_base(v_grid).cpu()

plt.figure()
# plt.plot(v_grid.cpu(), b_pert, label="With Perturbation")
# plt.plot(v_grid.cpu(), b_base, label="Baseline")
# plt.ylabel("Bid")
# plt.title("Learned Bidding Functions")

plt.plot(v_grid.cpu(), b_pert / b_base, label="Perturbation Bid / Baseline Bid")
plt.axhline(y=1, color='red', linestyle='--')
plt.ylabel("Bid Ratio")
plt.title("Ratio of Perturbed vs Baseline Bidding Functions")

plt.xlabel("Value")
plt.legend()
plt.savefig("bid_ratios.png")
plt.show()

def plot_mechanism_surface(mech, n_points=50):
    if mech is None:
        print("No mechanism to plot.")
        return

    x = torch.linspace(0, 1, n_points)
    y = torch.linspace(0, 1, n_points)
    grid_x, grid_y = torch.meshgrid(x, y, indexing='ij')
    bids_flat = torch.stack([grid_x.flatten(), grid_y.flatten()], dim=1).to(device)

    with torch.no_grad():
        eps = mech(bids_flat).cpu()
        z = eps[:, 0].view(n_points, n_points).numpy()

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_box_aspect((1, 1, 0.8))

    surf = ax.plot_surface(grid_x.numpy(), grid_y.numpy(), z,
                           cmap='viridis', edgecolor='none', antialiased=True)

    ax.set_title("Mechanism Perturbation ($\epsilon_1$) for Bidder 1", pad=20)
    ax.set_xlabel("Bid 1", labelpad=10)
    ax.set_ylabel("Bid 2", labelpad=10)
    ax.set_zlabel("Perturbation Value", labelpad=15)
    ax.zaxis.set_major_formatter(ticker.ScalarFormatter(useMathText=True))
    ax.ticklabel_format(style='sci', axis='z', scilimits=(0,0))
    ax.invert_xaxis()
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)

    plt.tight_layout()
    plt.savefig("perturbation.png", dpi=300)
    plt.show()

plot_mechanism_surface(mech)