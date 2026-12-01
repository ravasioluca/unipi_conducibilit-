import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from uncertainties import ufloat

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
INCERTEZZA_COSTANTE = 0.13 / np.sqrt(3)
SIGMA_X_CM = 0.005
DATA_DIR = "wrangled_data"

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "legend.fontsize": 18,
    "legend.title_fontsize": 20,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0,
})


# ---------------------------------------------------------------------------
# Loading temperature data (micro-mean and std per hole per measurement)
# ---------------------------------------------------------------------------
def hole_names(n_holes):
    return [f"{i + 1:02d}" for i in range(n_holes)]


def read_hole(path):
    """Return (micro-mean, std) for one hole file."""
    temp = pd.read_csv(path)["temperature"]
    # Se preferisci l'errore sulla media della singola sotto-serie usa:
    std = temp.std(ddof=1) / np.sqrt(len(temp))
    # std = temp.std(ddof=1)
    return temp.mean(), std


def load_folder(folder, n_holes, split_direction=False):
    forward_mean, backwards_mean = {}, {}
    forward_std, backwards_std = {}, {}

    for filename in os.listdir(folder):
        if not filename.endswith(".csv"):
            continue
        hole_number = filename.split("_")[-1].split(".")[0]
        mean_val, std_val = read_hole(os.path.join(folder, filename))

        if split_direction and len(filename.split("_")) != 2:
            backwards_mean[hole_number] = mean_val
            backwards_std[hole_number] = std_val
        else:
            forward_mean[hole_number] = mean_val
            forward_std[hole_number] = std_val

    def to_series(d):
        s = pd.Series(d, dtype=float)
        return s.reindex(hole_names(n_holes))

    if split_direction:
        return (
            (to_series(forward_mean), to_series(forward_std)),
            (to_series(backwards_mean), to_series(backwards_std)),
        )
    return (to_series(forward_mean), to_series(forward_std))


misurazioni_1_alluminio_forward, misurazioni_1_alluminio_backwards = load_folder(
    f"{DATA_DIR}/misurazioni_1_alluminio", 15, split_direction=True
)
misurazioni_1_rame_forward, misurazioni_1_rame_backwards = load_folder(
    f"{DATA_DIR}/misurazioni_1_rame", 20, split_direction=True
)
misurazioni_2_alluminio = load_folder(f"{DATA_DIR}/misurazioni_2_alluminio", 15)
misurazioni_3_alluminio = load_folder(f"{DATA_DIR}/misurazioni_3_alluminio", 15)


# ---------------------------------------------------------------------------
# Loading hole distances (cm from the hot end)
# ---------------------------------------------------------------------------
def load_distances(path):
    d = pd.read_csv(path)["Distanza dal lato caldo(cm)"].astype(float)
    d.index = hole_names(len(d))
    return d


dist_alluminio = load_distances(f"{DATA_DIR}/Distanza_fori/misure alluminio.csv")
dist_rame = load_distances(f"{DATA_DIR}/Distanza_fori/misure rame.csv")


# ---------------------------------------------------------------------------
# One point per hole: mean of the micro-means, with combined error
# ---------------------------------------------------------------------------
def collect_points(series_list, dist, sigma_r=INCERTEZZA_COSTANTE):
    """
    Aggrega le diverse campagne di misura per ciascun foro:
      mu_f        = mean(mu_j)
      sigma_f_raw = std(mu_j, ddof=1) / sqrt(N)
      sigma_f     = max(sigma_f_raw, min_subseries_std)
      sigma       = sqrt(sigma_f^2 + sigma_r^2)
    """
    means_list = [s[0] for s in series_list]
    stds_list = [s[1] for s in series_list]

    means = pd.concat(means_list, axis=1, keys=range(len(means_list)))
    sub_stds = pd.concat(stds_list, axis=1, keys=range(len(stds_list)))

    # Deviazione standard più piccola (non nulla) tra tutte le sotto-serie
    valid_stds = sub_stds[sub_stds > 0]
    max_subseries_std = valid_stds.max().max()
    if pd.isna(max_subseries_std):
        max_subseries_std = 0.0

    n = means.count(axis=1)
    y = means.mean(axis=1)
    sigma_f_raw = (means.std(axis=1, ddof=1) / np.sqrt(n)).fillna(0.0)

    # Impone la deviazione standard più piccola delle sotto-serie come soglia minima
    sigma_f = np.maximum(sigma_f_raw, max_subseries_std)

    print(f"Sigma f: {sigma_f}")
    print(f"Sigma f raw: {sigma_f_raw}")

    err = np.sqrt(sigma_f ** 2 + sigma_r ** 2)

    return pd.DataFrame({"x": dist, "y": y, "err": err, "n": n}).dropna()


aluminium_sets = [
    misurazioni_1_alluminio_forward,
    misurazioni_1_alluminio_backwards,
    misurazioni_2_alluminio,
    misurazioni_3_alluminio,
]
copper_sets = [
    misurazioni_1_rame_forward,
    misurazioni_1_rame_backwards,
]

all_points_alluminio = collect_points(aluminium_sets, dist_alluminio)
all_points_rame = collect_points(copper_sets, dist_rame)


# ---------------------------------------------------------------------------
# Linear fit + residuals
# ---------------------------------------------------------------------------
def linear(x, m, q):
    return m * x + q


def fit_and_plot(points, title, color):
    x = points["x"].to_numpy() / 100
    y = points["y"].to_numpy()
    err = points["err"].to_numpy()

    popt, pcov = curve_fit(linear, x, y, sigma=err, absolute_sigma=True)
    m, q = popt
    dm, dq = np.sqrt(np.diag(pcov))

    residuals = y - linear(x, *popt)
    chi2 = np.sum((residuals / err) ** 2)
    dof = len(x) - 2
    print(
        f"{title}: m = {m:.4f} ± {dm:.4f}, q = {q:.3f} ± {dq:.3f}, "
        f"chi2/dof = {chi2:.1f}/{dof} = {chi2/dof:.2f}"
    )

    m_u = ufloat(m, dm)
    if title == "Sbarra 20 fori":
        diameter = 2.5
    else:
        diameter = 2.52
    l_u = -1 / (m_u / (8 * 1.69 / 2) * (np.pi * (diameter / 100 / 2) ** 2))
    print(f"Conducibilità {title}: l = {l_u.nominal_value:.6g} +/- {l_u.std_dev:.6g}")

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(8, 7),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax1.plot(x, y, "o", color=color, label="Dati")
    xx = np.linspace(x.min(), x.max(), 200)
    ax1.plot(xx, linear(xx, *popt), "k-", label="Fit")
    ax1.set_ylabel("Temperatura (°C)")
    ax1.set_title(title)
    ax1.legend()

    ax2.errorbar(x, residuals, yerr=err, fmt="o", color=color, capsize=3)
    ax2.axhline(0, color="k", lw=1)
    ax2.set_xlabel("Distanza dall'estremo caldo (m)")
    ax2.set_ylabel("Residui (°C)")
    plt.savefig(title + ".pdf", bbox_inches="tight")
    plt.show()
    return popt, pcov


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
popt_al, pcov_al = fit_and_plot(all_points_alluminio, "Sbarra 15 fori", "tab:blue")
popt_co, pcov_co = fit_and_plot(all_points_rame, "Sbarra 20 fori", "tab:orange")