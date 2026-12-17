"""GLAS: cumulative retained GGN activity for five optimizers.
Plots for Appendix B.
"""
import ast, copy, json
from pathlib import Path
from io import StringIO
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

# Settings: the original full-batch Adam runs are the reference.
SEED, RANK, TARGET_RATIO = 0, 10, 1.5
CHECK_EVERY = 250
CFG = {
    # width, mini-batch size, full Adam steps, full GD cap, mini-SGD cap
    "known_noise": dict(width=50, batch=16, adam_steps=5000, gd_steps=250000, sgd_steps=750000),
    "concrete": dict(width=1000, batch=128, adam_steps=3000, gd_steps=100000, sgd_steps=240000),
}
ADAM_LR, SGD_LR, MOMENTUM_LR, MOMENTUM = 1e-3, 0.05, 0.01, 0.9
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "activity_results"
FIGURE_OUT = ROOT / "images"
OUT.mkdir(exist_ok=True)
torch.set_num_threads(6)
blas_limit = threadpool_limits(limits=6)

def get_data(problem):
    if problem == "known_noise":
        x = np.linspace(0, 1, 50).reshape(-1, 1)
        y = np.sin(4*np.pi*x) + np.sin(7*np.pi*x) + 0.1*np.random.RandomState(SEED).randn(50, 1)
        return x, y

    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=165)
    data = np.column_stack((dataset.data.features.values,
                            dataset.data.targets.values))
    data = (data - data.mean(0)) / data.std(0)
    train = data[:-int(0.1*len(data))]
    return train[:, :-1], train[:, -1:]

def train_model(template, x, y, settings, checkpoint):
    model = copy.deepcopy(template).to(x.device)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["settings"] == settings:
            model.load_state_dict(saved["weights"])
            print(f"  Loaded checkpoint | loss {saved['loss']:.5g}", flush=True)
            return model, saved["loss"], saved["step"], saved["updates"]
    batch, lr, budget, target = (settings[k] for k in ("batch", "lr", "budget", "target"))
    optimizer = (torch.optim.Adam(model.parameters(), lr=lr) if settings["adam"] else
                 torch.optim.SGD(model.parameters(), lr=lr, momentum=settings["momentum"]))
    rng = torch.Generator().manual_seed(SEED)
    position, best_loss, best_weights, best_step = len(x), float("inf"), None, 0
    for step in range(1, budget+1):
        if batch == len(x):
            xb, yb = x, y
        else:
            if position >= len(x):
                order, position = torch.randperm(len(x), generator=rng).to(x.device), 0
            indices = order[position:position+batch]
            position += batch
            xb, yb = x[indices], y[indices]
        optimizer.zero_grad(set_to_none=True)
        (0.5*(model(xb)-yb).square().mean()).backward()
        optimizer.step()
        if step == 1 or step % CHECK_EVERY == 0 or step == budget:
            with torch.no_grad():
                loss = float(0.5*(model(x)-y).square().mean())
            if not np.isfinite(loss):
                raise RuntimeError(f"Diverged at step {step}: reduce the learning rate.")
            if target is None or loss < best_loss:
                best_loss, best_step = loss, step
                best_weights = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if step == 1 or step % 1000 == 0 or step == budget:
                print(f"  Step {step:>7,} | full training half-MSE {loss:.5g}", flush=True)
            if target is not None and best_loss <= target:
                break
    model.load_state_dict(best_weights)
    torch.save(dict(settings=settings, weights=best_weights, loss=best_loss,
                    step=best_step, updates=step), checkpoint)
    return model, best_loss, best_step, step

def retained_ggn_activity(x, layers, rank):
    """Exact raw GGN activity, using the small sample-space Gram J J^T / N."""
    (w1,b1), (w2,b2), (w3,b3) = layers
    n = len(x)
    a1 = np.tanh(x @ w1.T + b1)
    a2 = np.tanh(a1 @ w2.T + b2)
    # Derivative of the scalar output with respect to each layer's preactivations.
    delta2 = (1-a2**2)*w3
    delta1 = (delta2 @ w2)*(1-a1**2)
    factors = [(x, delta1), (a1, delta2), (a2, np.ones((n, 1)))]
    # For each linear layer, the gradient is delta outer activation; +1 includes bias.
    gram = sum((a @ a.T + 1)*(delta @ delta.T) for a,delta in factors)/n
    values, u = eigh(gram, subset_by_index=[n-rank, n-1])
    values, u = values[::-1], u[:, ::-1]/np.sqrt(n)
    # J^T u_j / sqrt(N) = sqrt(lambda_j) p_j: accumulate its squared entries.
    scores = []
    for a,delta in factors:
        weight = np.zeros((delta.shape[1], a.shape[1]))
        bias = np.zeros(delta.shape[1])
        for uj in u.T:
            g = delta*uj[:, None]
            weight += (g.T @ a)**2
            bias += g.sum(0)**2
        scores.extend([weight.ravel(), bias])
    nu = np.concatenate(scores)
    assert np.isfinite(nu).all() and nu.sum() > 0
    np.testing.assert_allclose(nu.sum(), values.sum(), rtol=1e-8, atol=1e-12)
    kappa = np.cumsum(np.sort(nu)[::-1])
    return nu, kappa/kappa[-1], values

STYLES = {
    "Full-batch Adam": ("dodgerblue", "-", "o"),
    "Adam": ("dodgerblue", "--", "o"),
    "GD": ("tab:orange", "-", "o"),
    "SGD": ("tab:orange", "--", "o"),

    # "SGD with momentum": ("tab:red", "--", "o"),
}
def plot_activity(problem, curves):
    fig, ax = plt.subplots(figsize=(4, 3.2))
    for name,(color,ls,marker) in STYLES.items():
        kappa = curves[name]
        # Log-spaced points for a light vector PDF; all D values are saved in the NPZ.
        i = np.unique(np.geomspace(1, len(kappa), 600).astype(int))
        ax.plot(i, kappa[i-1], color=color, ls=ls, marker=marker, markersize=3,
                markevery=18, linewidth=1.5, label=name, markerfacecolor='none' if ls=="--" else color)
    ax.axhline(0.95, color="grey", ls="--", lw=1, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set(xscale="log", yscale="log", xlabel=r"activity-sorted index $i$", ylabel=r"cumulative activity $\kappa_i$")
    ax.xaxis.label.set_size(13)
    ax.yaxis.label.set_size(13)
    ax.legend(frameon=True, loc="lower right", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURE_OUT / f"optimizer_activity_scores_{problem}.{ext}", dpi=300)
    plt.close(fig)

def run_problem(problem, cfg):
    device = torch.device("cuda" if problem == "concrete" and torch.cuda.is_available() else "cpu")
    x_np, y_np = get_data(problem)
    x, y = (torch.tensor(a, dtype=torch.float32, device=device) for a in (x_np, y_np))
    n, b, w = len(x), cfg["batch"], cfg["width"]
    torch.manual_seed(SEED)
    template = nn.Sequential(nn.Linear(x.shape[1], w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, 1))
    # (name, batch size, learning rate, momentum, Adam?, maximum updates)
    runs = [
        ("Full-batch Adam", n, ADAM_LR, 0., True, cfg["adam_steps"]),
        ("Adam", b, ADAM_LR, 0., True, cfg["adam_steps"]*int(np.ceil(n/b))),
        ("GD", n, SGD_LR, 0., False, cfg["gd_steps"]),
        ("SGD", b, SGD_LR, 0., False, cfg["sgd_steps"]),
        # ("SGD with momentum", b, MOMENTUM_LR, MOMENTUM, False, cfg["sgd_steps"]),
    ]
    reference_loss, curves, summary = None, {}, []
    for name,batch,lr,momentum,adam,budget in runs:
        print(f"\n{problem} | {name} | batch={batch} | {device}", flush=True)
        target = None if reference_loss is None else TARGET_RATIO*reference_loss
        settings = dict(seed=SEED, width=w, batch=batch, lr=lr, momentum=momentum,
                        adam=adam, budget=budget, target=target, check_every=CHECK_EVERY)
        stem = OUT / f"{problem}_{name.lower().replace(' ', '_').replace('-', '_')}"
        model, loss, step, updates = train_model(template, x, y, settings, stem.with_suffix(".pt"))
        if reference_loss is None:
            reference_loss = loss
        if target is not None and loss > target:
            print(f"  WARNING: target {target:.5g} not reached.", flush=True)
        layers = [(layer.weight.detach().cpu().double().numpy(), layer.bias.detach().cpu().double().numpy())
                  for layer in model if isinstance(layer, nn.Linear)]
        nu, kappa, eigvals = retained_ggn_activity(x.cpu().double().numpy(), layers, RANK)
        curves[name] = kappa
        count95 = np.searchsorted(kappa, .95)+1
        np.savez(stem.with_suffix(".npz"), nu=nu, kappa=kappa, eigvals=eigvals,
                 rank=RANK, loss=loss, step=step, updates=updates, batch=batch, lr=lr,
                 momentum=momentum, seed=SEED, parameters_95=count95, D=len(nu),
                 loss_ratio=loss/reference_loss)
        summary.append(f"{name:20s} {step:>8,} {loss:>11.5g} {loss/reference_loss:>8.3f} {count95:>10,} {100*count95/len(nu):>8.3f}")
        del model
    print(f"\n{problem} (d={RANK})\n{'Optimizer':20s} {'Step':>8s} {'Half-MSE':>11s} {'Ratio':>8s} {'95% count':>10s} {'95%':>8s}")
    print("\n".join(summary), flush=True)
    plot_activity(problem, curves)

if __name__ == "__main__":
    for problem, cfg in CFG.items():
        run_problem(problem, cfg)
