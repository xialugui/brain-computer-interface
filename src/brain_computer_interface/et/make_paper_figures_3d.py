"""3D and animated figures for PAPER_ET_ENERGY_LANDSCAPE.md.

Outputs (under ``paper_figures/``):

* ``fig5_landscape_3d.png``: 3D energy surface with gradient-flow trajectories.
* ``fig6_landscape_flow.gif``: animation of the gradient flow on the landscape.
* ``fig7_token_dynamics_3d.png``: real ET token trajectories (trained hybrid, sub01),
  projected by LDA, with energy on the z axis.
* ``fig8_token_dynamics.gif``: animation of the same trajectories in the LD1-LD2 plane.
* ``fig9_energy_variance.png``: energy and token variance along the ET steps.
"""

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401,E402

from brain_computer_interface.et.original.bci2a import CLASS_NAMES, load_subject
from brain_computer_interface.et.original.reproduce import (
    build_model,
    segmentation_reconstruction,
    set_seed,
)

from pathlib import Path

OUT = Path(__file__).resolve().parent / "paper_figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
STARTS = np.array(
    [[-2.6, 2.4], [-0.2, 2.6], [2.4, 2.2], [2.6, -1.4], [-2.4, -2.4], [0.4, -2.6]]
)


def landscape_energy(px, py):
    """A synthetic three-basin energy for the conceptual figures."""
    energy = 0.06 * (px**2 + py**2)
    energy -= 2.2 * np.exp(-(((px - 1.1) ** 2 + (py - 1.0) ** 2) / 0.55))
    energy -= 1.7 * np.exp(-(((px + 1.4) ** 2 + (py + 1.0) ** 2) / 0.75))
    energy -= 1.1 * np.exp(-(((px + 0.4) ** 2 + (py - 1.6) ** 2) / 0.45))
    return energy


def landscape_grad(px, py, eps=1e-3):
    gx = (landscape_energy(px + eps, py) - landscape_energy(px - eps, py)) / (2 * eps)
    gy = (landscape_energy(px, py + eps) - landscape_energy(px, py - eps)) / (2 * eps)
    return gx, gy


def trajectory(start, steps=60, lr=0.12):
    px, py = start
    path = [(px, py)]
    for _ in range(steps):
        gx, gy = landscape_grad(px, py)
        px, py = px - lr * gx, py - lr * gy
        path.append((px, py))
    return np.array(path)


def fig_landscape_3d():
    x = np.linspace(-3.2, 3.2, 140)
    y = np.linspace(-3.2, 3.2, 140)
    xx, yy = np.meshgrid(x, y)
    zz = landscape_energy(xx, yy)
    fig = plt.figure(figsize=(7.2, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(
        xx, yy, zz, cmap="viridis", alpha=0.88, linewidth=0, antialiased=True
    )
    for start in STARTS:
        path = trajectory(start)
        zs = landscape_energy(path[:, 0], path[:, 1]) + 0.04
        ax.plot(path[:, 0], path[:, 1], zs, color="#ffdddd", linewidth=1.5)
        ax.scatter(
            path[0, 0],
            path[0, 1],
            landscape_energy(*path[0]) + 0.06,
            color="white",
            edgecolor="black",
            s=26,
        )
        ax.scatter(
            path[-1, 0],
            path[-1, 1],
            landscape_energy(*path[-1]) + 0.06,
            color="#ff3b30",
            marker="X",
            s=44,
        )
    ax.set_xlabel("token coord 1")
    ax.set_ylabel("token coord 2")
    ax.set_zlabel("energy E")
    ax.set_title("Energy landscape and gradient flow (schematic)")
    ax.view_init(elev=30, azim=-55)
    fig.colorbar(surf, ax=ax, shrink=0.6, label="energy")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_landscape_3d.png", dpi=170)
    plt.close(fig)


def fig_landscape_gif():
    x = np.linspace(-3.2, 3.2, 240)
    y = np.linspace(-3.2, 3.2, 240)
    xx, yy = np.meshgrid(x, y)
    zz = landscape_energy(xx, yy)
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.contourf(xx, yy, zz, levels=35, cmap="viridis", alpha=0.85)
    ax.contour(xx, yy, zz, levels=22, colors="white", linewidths=0.3, alpha=0.5)
    paths = [trajectory(start) for start in STARTS]
    lines = [ax.plot([], [], color="#ffdddd", linewidth=1.1)[0] for _ in paths]
    dots = [
        ax.plot([], [], marker="o", color="white", markeredgecolor="black", ms=6)[0]
        for _ in paths
    ]
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_xlabel("token coord 1")
    ax.set_ylabel("token coord 2")

    def update(frame):
        for line, dot, path in zip(lines, dots, paths):
            sub = path[: frame + 1]
            line.set_data(sub[:, 0], sub[:, 1])
            dot.set_data([path[frame, 0]], [path[frame, 1]])
        ax.set_title(f"Gradient flow on the energy landscape, step t={frame}")
        return lines + dots

    animation = FuncAnimation(
        fig, update, frames=len(paths[0]), interval=80, blit=False
    )
    animation.save(OUT / "fig6_landscape_flow.gif", writer=PillowWriter(fps=12))
    plt.close(fig)



def train_model(epochs=400):
    """Train the hybrid ET (d2, fixed alpha) on subject 01 for the trajectory plots."""
    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train, y_train, X_test, y_test, _ = load_subject(1)
    model = build_model(
        22,
        1000,
        4,
        backend="et-conformer-hybrid",
        transformer_depth=2,
        fusion="serial",
        learnable_step=False,
        update_mode="analytic",
        n_steps=8,
        step_size=0.02,
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=2e-4, betas=(0.5, 0.999), weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    dataset = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(dataset, batch_size=72, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            aug_x, aug_y = segmentation_reconstruction(X_train, y_train, 72, 4)
            xb = torch.cat([xb, torch.from_numpy(aug_x).to(device)])
            yb = torch.cat([yb, torch.from_numpy(aug_y).to(device)])
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test).float().to(device))
        accuracy = float((logits.argmax(1).cpu().numpy() == y_test).mean())
    print(f"sub01 test accuracy after {epochs} epochs: {accuracy * 100:.2f}%")
    return model, X_test, y_test, device


@torch.no_grad()
def capture_trial(model, x, device, n_steps=8):
    """Run the hybrid forward manually and record tokens / energy / variance per step."""
    xb = torch.from_numpy(x[None]).float().to(device)
    tokens = model.tokenizer(xb) + model.pos_embed
    tokens = model.transformer(tokens)
    means = [tokens.mean(dim=1)[0].cpu().numpy()]
    variances = [float(tokens.var(dim=1, unbiased=False).mean())]
    energies = [float(model.et.et.energy(model.et.lnorm(tokens)))]
    for _ in range(n_steps):
        tokens, energy = model.et._analytic_step(tokens)
        means.append(tokens.mean(dim=1)[0].cpu().numpy())
        variances.append(float(tokens.var(dim=1, unbiased=False).mean()))
        energies.append(float(energy))
    return np.stack(means), np.array(energies), np.array(variances)


def capture_subject(model, X, y, device, n_per_class=8):
    indices = []
    for cls in range(4):
        indices.extend(list(np.where(y == cls)[0][:n_per_class]))
    means, energies, variances = [], [], []
    for index in indices:
        mean, energy, variance = capture_trial(model, X[index], device)
        means.append(mean)
        energies.append(energy)
        variances.append(variance)
    return (
        np.stack(means),
        np.stack(energies),
        np.stack(variances),
        np.asarray(indices),
    )


def project_states(means, labels):
    """Supervised 2D projection (LDA) fitted on the final ET state, with PCA fallback."""
    n_trials, n_steps, dim = means.shape
    try:
        lda = LinearDiscriminantAnalysis(n_components=2)
        lda.fit(means[:, -1, :], labels)
        flat = lda.transform(means.reshape(-1, dim))
        return flat.reshape(n_trials, n_steps, 2), ("LD1", "LD2")
    except Exception:
        from sklearn.decomposition import PCA

        pca = PCA(n_components=2).fit(means.reshape(-1, dim))
        flat = pca.transform(means.reshape(-1, dim))
        return flat.reshape(n_trials, n_steps, 2), ("PC1", "PC2")


def plot_token_dynamics_3d(projection, energies, labels, axis_names):
    n_steps = projection.shape[1]
    centroids = np.stack(
        [projection[labels == cls].mean(axis=0) for cls in range(4)]
    )
    class_energy = np.stack([energies[labels == cls].mean(axis=0) for cls in range(4)])
    fig = plt.figure(figsize=(7.4, 5.6))
    ax = fig.add_subplot(111, projection="3d")
    for cls in range(4):
        ax.plot(
            centroids[cls, :, 0],
            centroids[cls, :, 1],
            class_energy[cls],
            marker="o",
            color=COLORS[cls],
            label=CLASS_NAMES[cls],
            linewidth=1.8,
            markersize=4,
        )
        ax.text(
            centroids[cls, 0, 0],
            centroids[cls, 0, 1],
            class_energy[cls, 0],
            "X0",
            fontsize=7,
        )
        ax.text(
            centroids[cls, -1, 0],
            centroids[cls, -1, 1],
            class_energy[cls, -1],
            "X*",
            fontsize=7,
        )
    ax.set_xlabel(axis_names[0])
    ax.set_ylabel(axis_names[1])
    ax.set_zlabel("energy E")
    ax.set_title(
        f"ET token dynamics (subject 01, session E, T={n_steps - 1} steps)"
    )
    ax.legend(fontsize=7)
    ax.view_init(elev=20, azim=-60)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_token_dynamics_3d.png", dpi=170)
    plt.close(fig)


def plot_token_dynamics_gif(projection, labels, axis_names):
    centroids = np.stack(
        [projection[labels == cls].mean(axis=0) for cls in range(4)]
    )
    n_steps = centroids.shape[1]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    lines = [
        ax.plot([], [], color=COLORS[cls], linewidth=1.6, label=CLASS_NAMES[cls])[0]
        for cls in range(4)
    ]
    dots = [
        ax.plot([], [], marker="o", color=COLORS[cls], markersize=7)[0]
        for cls in range(4)
    ]
    xs, ys = centroids[:, :, 0], centroids[:, :, 1]
    margin_x = 0.1 * (xs.max() - xs.min() + 1e-6)
    margin_y = 0.1 * (ys.max() - ys.min() + 1e-6)
    ax.set_xlim(xs.min() - margin_x, xs.max() + margin_x)
    ax.set_ylim(ys.min() - margin_y, ys.max() + margin_y)
    ax.set_xlabel(axis_names[0])
    ax.set_ylabel(axis_names[1])
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    def update(frame):
        for line, dot, cls in zip(lines, dots, range(4)):
            line.set_data(centroids[cls, : frame + 1, 0], centroids[cls, : frame + 1, 1])
            dot.set_data([centroids[cls, frame, 0]], [centroids[cls, frame, 1]])
        ax.set_title(f"ET token centroids, step t={frame}")
        return lines + dots

    animation = FuncAnimation(fig, update, frames=n_steps, interval=600, blit=False)
    animation.save(OUT / "fig8_token_dynamics.gif", writer=PillowWriter(fps=2))
    plt.close(fig)


def plot_energy_variance(energies, variances, labels):
    class_energy = np.stack([energies[labels == cls].mean(axis=0) for cls in range(4)])
    class_var = np.stack([variances[labels == cls].mean(axis=0) for cls in range(4)])
    steps = np.arange(energies.shape[1])
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2))
    for cls in range(4):
        axes[0].plot(
            steps, class_energy[cls], marker="o", color=COLORS[cls],
            label=CLASS_NAMES[cls],
        )
        axes[1].plot(
            steps, class_var[cls], marker="o", color=COLORS[cls],
            label=CLASS_NAMES[cls],
        )
    axes[0].set_xlabel("ET step t")
    axes[0].set_ylabel("energy E")
    axes[0].set_title("Energy along the ET steps")
    axes[1].set_xlabel("ET step t")
    axes[1].set_ylabel("token variance")
    axes[1].set_title("Token variance (oversmoothing diagnostic)")
    axes[0].grid(alpha=0.25)
    axes[1].grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig9_energy_variance.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    fig_landscape_3d()
    fig_landscape_gif()
    model, X_test, y_test, device = train_model(epochs=400)
    means, energies, variances, indices = capture_subject(
        model, X_test, y_test, device, n_per_class=8
    )
    labels = y_test[indices]
    projection, axis_names = project_states(means, labels)
    plot_token_dynamics_3d(projection, energies, labels, axis_names)
    plot_token_dynamics_gif(projection, labels, axis_names)
    plot_energy_variance(energies, variances, labels)
    print("3D/animated figures written to", OUT)
