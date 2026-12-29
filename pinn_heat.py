import argparse
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


def reference_temperature(x, t, alpha=0.1):
    """Analytical reference for T_t = alpha*T_xx with T(0,t)=T(1,t)=0."""
    return np.exp(-(np.pi ** 2) * alpha * t) * np.sin(np.pi * x)


class PINN(nn.Module):
    def __init__(self, width=32, depth=3):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


def derivative(y, x):
    return torch.autograd.grad(
        y, x, grad_outputs=torch.ones_like(y),
        create_graph=True, retain_graph=True
    )[0]


def main():
    parser = argparse.ArgumentParser(description="Educational heat-equation PINN demo")
    parser.add_argument("--epochs", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)

    alpha = 0.1
    model = PINN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_history = []

    # Synthetic telemetry: noisy observations at selected positions and times.
    n_data = 160
    xd = np.random.uniform(0, 1, (n_data, 1))
    td = np.random.uniform(0, 1, (n_data, 1))
    yd = reference_temperature(xd, td, alpha) + np.random.normal(0, 0.01, (n_data, 1))
    xd_t = torch.tensor(xd, dtype=torch.float32, device=device)
    td_t = torch.tensor(td, dtype=torch.float32, device=device)
    yd_t = torch.tensor(yd, dtype=torch.float32, device=device)

    # Initial-condition points: T(x,0)=sin(pi*x).
    xi = torch.rand(160, 1, device=device)
    ti = torch.zeros_like(xi)
    yi = torch.sin(np.pi * xi)

    # Boundary-condition points: T(0,t)=T(1,t)=0.
    tb = torch.rand(160, 1, device=device)
    xb0, xb1 = torch.zeros_like(tb), torch.ones_like(tb)

    for epoch in range(args.epochs):
        optimizer.zero_grad()

        # Collocation points for the governing-equation residual.
        xr = torch.rand(512, 1, device=device, requires_grad=True)
        tr = torch.rand(512, 1, device=device, requires_grad=True)
        pred_r = model(xr, tr)
        pred_t = derivative(pred_r, tr)
        pred_x = derivative(pred_r, xr)
        pred_xx = derivative(pred_x, xr)
        residual = pred_t - alpha * pred_xx

        data_loss = torch.mean((model(xd_t, td_t) - yd_t) ** 2)
        residual_loss = torch.mean(residual ** 2)
        initial_loss = torch.mean((model(xi, ti) - yi) ** 2)
        boundary_loss = (
            torch.mean(model(xb0, tb) ** 2) +
            torch.mean(model(xb1, tb) ** 2)
        )
        total_loss = (
            data_loss + residual_loss +
            boundary_loss + initial_loss
        )
        total_loss.backward()
        optimizer.step()
        loss_history.append(float(total_loss.detach().cpu()))

        if (epoch + 1) % 200 == 0:
            print(
                f"Epoch {epoch + 1:4d}/{args.epochs} | "
                f"total={loss_history[-1]:.6f} "
                f"data={data_loss.item():.6f} "
                f"residual={residual_loss.item():.6f}"
            )

    # Temperature field prediction.
    x_grid = np.linspace(0, 1, 100)
    t_grid = np.linspace(0, 1, 100)
    X, TT = np.meshgrid(x_grid, t_grid)
    with torch.no_grad():
        xt = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
        tt = torch.tensor(TT.reshape(-1, 1), dtype=torch.float32, device=device)
        Z = model(xt, tt).cpu().numpy().reshape(X.shape)

    plt.figure(figsize=(7, 5))
    contour = plt.contourf(X, TT, Z, levels=25)
    plt.colorbar(contour, label="Predicted temperature (normalized)")
    plt.xlabel("Position x")
    plt.ylabel("Time t")
    plt.title("PINN temperature field (synthetic demonstration)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "temperature_field.png"), dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(loss_history)
    plt.yscale("log")
    plt.xlabel("Training epoch")
    plt.ylabel("Total loss")
    plt.title("PINN training-loss trend")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_loss.png"), dpi=160)
    plt.close()

    # Compare at a representative time.
    t_eval = 0.35
    x_eval = np.linspace(0, 1, 150).reshape(-1, 1)
    t_eval_arr = np.full_like(x_eval, t_eval)
    with torch.no_grad():
        pred = model(
            torch.tensor(x_eval, dtype=torch.float32, device=device),
            torch.tensor(t_eval_arr, dtype=torch.float32, device=device)
        ).cpu().numpy().flatten()
    ref = reference_temperature(x_eval, t_eval_arr, alpha).flatten()

    mae = float(np.mean(np.abs(pred - ref)))
    rmse = float(np.sqrt(np.mean((pred - ref) ** 2)))

    plt.figure(figsize=(7, 4))
    plt.plot(x_eval, ref, label="Reference solution")
    plt.plot(x_eval, pred, "--", label="PINN prediction")
    plt.xlabel("Position x")
    plt.ylabel("Normalized temperature")
    plt.title(f"Reference vs PINN prediction at t={t_eval}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "reference_vs_prediction.png"), dpi=160)
    plt.close()

    # Evaluate the equation residual on a separate set of points.
    xr_eval = torch.rand(1000, 1, device=device, requires_grad=True)
    tr_eval = torch.rand(1000, 1, device=device, requires_grad=True)
    ur = model(xr_eval, tr_eval)
    ut = derivative(ur, tr_eval)
    ux = derivative(ur, xr_eval)
    uxx = derivative(ux, xr_eval)
    residual_norm = float(torch.sqrt(torch.mean((ut - alpha * uxx) ** 2)).detach().cpu())

    metrics = {
        "demonstration_only": True,
        "data_source": "synthetic analytical reference with added observation noise",
        "epochs": args.epochs,
        "mae_vs_reference": mae,
        "rmse_vs_reference": rmse,
        "equation_residual_rmse": residual_norm,
        "final_training_loss": loss_history[-1]
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Small telemetry monitoring table matching the report's example view.
    with open(os.path.join(out_dir, "telemetry_monitoring.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Telemetry channel", "Example observation", "Physics check"])
        writer.writerow(["Temperature sensor", "Synthetic temperature at known x and t", "Heat-equation residual and boundary temperature"])
        writer.writerow(["Velocity sensor", "Not simulated in this heat-only implementation", "Momentum-equation residual (future extension)"])
        writer.writerow(["Pressure sensor", "Not simulated in this heat-only implementation", "Pressure-gradient consistency (future extension)"])
        writer.writerow(["Flow-rate sensor", "Not simulated in this heat-only implementation", "Continuity / mass-conservation residual (future extension)"])

    print("\nEvaluation metrics (synthetic demonstration):")
    print(json.dumps(metrics, indent=2))
    print(f"\nFigures and metrics saved in: {out_dir}")


if __name__ == "__main__":
    main()
