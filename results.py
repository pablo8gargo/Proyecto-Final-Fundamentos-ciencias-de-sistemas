from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from config import OUTPUT_DIR, STATE_NAMES, T

def normalized_rmse(prediction: np.ndarray, reference: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((prediction - reference) ** 2, axis=0)) / amplitude

def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def save_reference_figure(t: np.ndarray, states: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, name in enumerate(STATE_NAMES):
        axes[0].plot(t, states[:, k], label=name)
    axes[0].set_xlabel('Tiempo (u.t.)')
    axes[0].set_ylabel('Población (unidades relativas)')
    axes[0].set_title('Solución de referencia')
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(states[:, 0], states[:, 1], color='tab:purple')
    axes[1].set_xlabel('Presas (unidades relativas)')
    axes[1].set_ylabel('Depredadores (unidades relativas)')
    axes[1].set_title('Plano de fase')
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'solucion_referencia.png', dpi=180)
    plt.close(fig)

def save_prediction_figure(t: np.ndarray, states: np.ndarray, observed_times: np.ndarray, observed: np.ndarray, predictions: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)
    for k, name in enumerate(STATE_NAMES):
        axes[k].plot(t, states[:, k], color='black', linewidth=2, label='Referencia')
        axes[k].scatter(observed_times, observed[:, k], s=24, color='tab:gray', alpha=0.8, label='Datos ruidosos (N=20)', zorder=3)
        for label, values in predictions.items():
            axes[k].plot(t, values[:, k], label=label, linewidth=1.4)
        axes[k].axvline(T / 2, color='tab:red', linestyle='--', linewidth=1)
        axes[k].set_xlabel('Tiempo (u.t.)')
        axes[k].set_ylabel(f'{name}\n(unidades relativas)')
        axes[k].grid(alpha=0.25)
        axes[k].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / 'predicciones_N20.png', dpi=180)
    plt.close(fig)
