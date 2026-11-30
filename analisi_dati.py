import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
INCERTEZZA_COSTANTE = 0.13
SIGMA_X_CM = 0.005  
DATA_DIR = "wrangled_data"

plt.rcParams.update({
    "font.size": 16,          # base size (tick labels, legend, text)
    "axes.labelsize": 20,     # x and y axis labels
    "axes.titlesize": 24,     # plot title
    "xtick.labelsize": 16,    # x tick numbers
    "ytick.labelsize": 16,    # y tick numbers
    "legend.fontsize": 18,    # legend text
})

# ---------------------------------------------------------------------------
# Loading temperature data
# ---------------------------------------------------------------------------
def hole_names(n_holes):
    return [f"{i + 1:02d}" for i in range(n_holes)]


def read_hole(path):
    """Return (mean temperature, uncertainty) for one hole file."""
    temp = pd.read_csv(path)["temperature"]
    err = np.sqrt((temp.std() / np.sqrt(len(temp))) ** 2 + INCERTEZZA_COSTANTE ** 2)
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
    d.index = hole_names(len(d))  # row 1 -> hole "01", row 2 -> "02", ...
    return d


dist_alluminio = load_distances(f"{DATA_DIR}/Distanza_fori/misure alluminio.csv")
dist_rame = load_distances(f"{DATA_DIR}/Distanza_fori/misure rame.csv")


# ---------------------------------------------------------------------------
# Merge all datasets of one metal into a single table of points
# ---------------------------------------------------------------------------
def collect_points(df, dist):
    """Align mean/err with hole distances; drop holes with missing data."""
    return pd.DataFrame(
        {"x": dist, "y": df.loc["mean"], "err": df.loc["err"]}
    ).dropna()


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

all_points_alluminio = pd.concat(
    [collect_points(df, dist_alluminio) for df in aluminium_sets], ignore_index=True
)
all_points_rame = pd.concat(
    [collect_points(df, dist_rame) for df in copper_sets], ignore_index=True
)


# ---------------------------------------------------------------------------
# Linear fit + residuals
# ---------------------------------------------------------------------------
def linear(x, m, q):
    return m * x + q


def fit_and_plot(points, title, color):
    x   = points["x"].to_numpy()
    y   = points["y"].to_numpy()
    err = points["err"].to_numpy()

    # weighted linear fit
    popt, pcov = curve_fit(linear, x, y, sigma=err, absolute_sigma=True)
    m, q = popt
    dm, dq = np.sqrt(np.diag(pcov))

    # residuals and chi-squared
    residuals = y - linear(x, *popt)
    chi2 = np.sum((residuals / err) ** 2)
    dof = len(x) - 2
    print(f"{title}: m = {m:.4f} ± {dm:.4f}, q = {q:.3f} ± {dq:.3f}, "
          f"chi2/dof = {chi2:.1f}/{dof} = {chi2/dof:.2f}")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 7),
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
    )

    # top: data + fit
    ax1.errorbar(x, y, yerr=err, fmt=".", color=color, capsize=3, label="Dati")
    xx = np.linspace(x.min(), x.max(), 200)
    ax1.plot(xx, linear(xx, *popt), "k-",
             label="Fit")
    ax1.set_ylabel("Temperatura")
    ax1.set_title(title)
    ax1.legend()

    # bottom: residuals
    ax2.errorbar(x, residuals, yerr=err, fmt="o", color=color, capsize=3)
    ax2.axhline(0, color="k", lw=1)
    ax2.set_xlabel("Distanza dall'estremo caldo (cm)")
    ax2.set_ylabel("Residui")

    plt.show()
    return popt, pcov


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
fit_and_plot(all_points_alluminio, "Alluminio", "tab:blue")
fit_and_plot(all_points_rame, "Rame", "tab:orange")
