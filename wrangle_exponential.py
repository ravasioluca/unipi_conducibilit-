import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("/home/lucar/Documents/relazioni_laboratorio/unipi_conducibilit-/raw_data/esponenziali/data.csv", comment="#", names = ["pin", "time", "temp"])

df = df[df["pin"] == 1]

def maximize_plot_window(fig=None):
    if fig is None:
        fig = plt.gcf()

    manager = fig.canvas.manager
    if manager is None:
        return

    backend = plt.get_backend().lower()

    if "qt" in backend:
        manager.window.showMaximized()
    elif "tk" in backend:
        try:
            manager.window.state("zoomed")  # Windows / macOS
        except Exception:
            manager.window.attributes("-zoomed", True)  # X11 / Linux
    elif "wx" in backend:
        manager.frame.Maximize(True)
    else:
        # Fallback if a custom manager exposes full_screen_toggle or resize
        if hasattr(manager, "window") and hasattr(manager.window, "showMaximized"):
            manager.window.showMaximized()

for i in range(15):
    fig, ax = plt.subplots()
    ax.plot(df["time"], df["temp"])

    maximize_plot_window(fig)
    plt.show()

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    subset = df[(df["time"] >= xmin) & (df["time"] <= xmax)]
    subset = subset[(df["temp"] >= ymin) & (subset["temp"] <= ymax)]
    subset.to_csv(f"wrangled_data/esponenziali/pin1_{i}.csv", index=False)
    print(f"Esportate {len(subset)} righe nell'intervallo [{xmin}, {xmax}]")