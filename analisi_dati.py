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
    "font.size": 16,
    "axes.labelsize": 20,
    "axes.titlesize": 24,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 18,
})

# ---------------------------------------------------------------------------
# Loading temperature data (one micro-mean per hole per measurement)
# ---------------------------------------------------------------------------
def hole_names(n_holes):
    return [f"{i + 1:02d}" for i in range(n_holes)]


def read_hole(path):
    """Return (micro-mean, uncertainty) for one hole file.
    The uncertainty is the error on the micro-mean plus the instrumental one."""
    temp = pd.read_csv(path)["temperature"]
    err = np.sqrt((temp.std() / np.sqrt(len(temp))) ** 2)
    return temp.mean(), err


def load_folder(folder, n_holes, split_direction=False):
    forward, backwards = {}, {}

    for filename in os.listdir(folder):
        if not filename.endswith(".csv"):
            continue
        hole_number = filename.split("_")[-1].split(".")[0]
        values = read_hole(os.path.join(folder, filename))

        if split_direction and len(filename.split("_")) != 2:
            backwards[hole_number] = values
        else:
            forward[hole_number] = values

    def to_df(d):
        df = pd.DataFrame(d, index=["mean", "err"]).astype(float)
        return df.reindex(columns=hole_names(n_holes))

    if split_direction:
        return to_df(forward), to_df(backwards)
    return to_df(forward)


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
def collect_points(dfs, dist):
    """
    dfs: list of DataFrames (rows 'mean' and 'err', columns = holes), one per measurement.

    For each hole:
      w        = 1 / err_i^2
      y        = sum(w_i * mean_i) / sum(w_i)          (weighted mean)
      err_prop = sqrt(1 / sum(w_i))                    (error of the weighted mean)
      err_scat = std(micro-means, ddof=1) / sqrt(N)    (scatter between measurements)
      err      = sqrt(err_prop^2 + err_scat^2 + INCERTEZZA_COSTANTE^2)
    """
    means = pd.concat([df.loc["mean"] for df in dfs], axis=1, keys=range(len(dfs)))
    errs = pd.concat([df.loc["err"] for df in dfs], axis=1, keys=range(len(dfs)))

    valid = means.notna() & errs.notna() & (errs > 0)
    means = means.where(valid)
    errs = errs.where(valid)

    n = means.count(axis=1)
    weights = 1.0 / (errs ** 2)
    sum_weights = weights.sum(axis=1, min_count=1)

    y = (means * weights).sum(axis=1, min_count=1) / sum_weights
    err_prop = np.sqrt(1.0 / sum_weights)
    err_scat = (means.std(axis=1, ddof=1) / np.sqrt(n)).fillna(0.0)  # N=1 -> no scatter term
    err = np.sqrt(err_prop ** 2 + err_scat ** 2 + INCERTEZZA_COSTANTE ** 2)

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
    x   = points["x"].to_numpy()/100
    y   = points["y"].to_numpy()
    err = points["err"].to_numpy()

    popt, pcov = curve_fit(linear, x, y, sigma=err, absolute_sigma=True)
    m, q = popt
    dm, dq = np.sqrt(np.diag(pcov))

    residuals = y - linear(x, *popt)
    chi2 = np.sum((residuals / err) ** 2)
    dof = len(x) - 2
    print(f"{title}: m = {m:.4f} ± {dm:.4f}, q = {q:.3f} ± {dq:.3f}, "
          f"chi2/dof = {chi2:.1f}/{dof} = {chi2/dof:.2f}")

    m_u = ufloat(m, dm)
    if title=="Rame":
        diameter = 2.5
    else:
        diameter = 2.52
    l_u = -1/(m_u/(8.3 * 1.69 / 2) * (np.pi * (diameter/100/2)**2))
    print(f"Conducibilità {title}: l = {l_u.nominal_value:.6g} +/- {(l_u.std_dev*np.sqrt(chi2/dof)):.6g}")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 7),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    ax1.errorbar(x, y, yerr=err, fmt=".", color=color, capsize=3, label="Dati")
    xx = np.linspace(x.min(), x.max(), 200)
    ax1.plot(xx, linear(xx, *popt), "k-", label="Fit")
    ax1.set_ylabel("Temperatura")
    ax1.set_title(title)
    ax1.legend()

    ax2.errorbar(x, residuals, yerr=err, fmt="o", color=color, capsize=3)
    ax2.axhline(0, color="k", lw=1)
    ax2.set_xlabel("Distanza dall'estremo caldo (cm)")
    ax2.set_ylabel("Residui")
    plt.savefig(title + ".pdf", bbox_inches="tight")
    plt.show()
    return popt, pcov


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
popt_al, pcov_al = fit_and_plot(all_points_alluminio, "Alluminio", "tab:blue")
popt_co, pcov_co = fit_and_plot(all_points_rame, "Rame", "tab:orange")
