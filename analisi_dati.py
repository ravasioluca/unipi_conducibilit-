import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import scipy as sp
import os

INCERTEZZA_COSTANTE = 0.13

misurazioni_1_alluminio_forward = pd.DataFrame(columns = [f"{i+1:02d}" for i in range(15)])
misurazioni_1_alluminio_backwards = pd.DataFrame(columns = [f"{i+1:02d}" for i in range(15)])

misurazioni_1_rame_forward = pd.DataFrame(columns = [f"{i+1:02d}" for i in range(20)])
misurazioni_1_rame_backwards = pd.DataFrame(columns = [f"{i+1:02d}" for i in range(20)])

misurazioni_2_alluminio = pd.DataFrame(columns = [f"{i+1:02d}" for i in range(15)])
misurazioni_3_alluminio = pd.DataFrame(columns = [f"{i+1:02d}" for i in range(15)])

for hole in os.listdir("wrangled_data/misurazioni_1_alluminio"):
    hole_number = hole.split("_")[-1].split(".")[0]

    hole_df = pd.read_csv(f"wrangled_data/misurazioni_1_alluminio/{hole}")
    incertezza = np.sqrt((hole_df["temperature"].std() / np.sqrt(len(hole_df["temperature"])))**2 + INCERTEZZA_COSTANTE**2)
    if len(hole.split("_")) == 2:
        misurazioni_1_alluminio_forward[hole_number] = (hole_df["temperature"].mean(), incertezza)
    else:
        misurazioni_1_alluminio_backwards[hole_number] = (hole_df["temperature"].mean(), incertezza)

for hole in os.listdir("wrangled_data/misurazioni_1_rame"):
    hole_number = hole.split("_")[-1].split(".")[0]
    hole_df = pd.read_csv(f"wrangled_data/misurazioni_1_rame/{hole}")
    incertezza = np.sqrt((hole_df["temperature"].std() / np.sqrt(len(hole_df["temperature"])))**2 + INCERTEZZA_COSTANTE**2)
    if len(hole.split("_")) == 2:
        misurazioni_1_rame_forward[hole_number] = (hole_df["temperature"].mean(), incertezza)
    else:
        misurazioni_1_rame_backwards[hole_number] = (hole_df["temperature"].mean(), incertezza)

for hole in os.listdir("wrangled_data/misurazioni_2_alluminio"):
    hole_number = hole.split("_")[-1].split(".")[0]
    hole_df = pd.read_csv(f"wrangled_data/misurazioni_2_alluminio/{hole}")
    incertezza = np.sqrt((hole_df["temperature"].std() / np.sqrt(len(hole_df["temperature"])))**2 + INCERTEZZA_COSTANTE**2)
    misurazioni_2_alluminio[hole_number] = (hole_df["temperature"].mean(), incertezza)

for hole in os.listdir("wrangled_data/misurazioni_3_alluminio"):
    hole_number = hole.split("_")[-1].split(".")[0]
    hole_df = pd.read_csv(f"wrangled_data/misurazioni_3_alluminio/{hole}")
    incertezza = np.sqrt((hole_df["temperature"].std() / np.sqrt(len(hole_df["temperature"])))**2 + INCERTEZZA_COSTANTE**2)
    misurazioni_3_alluminio[hole_number] = (hole_df["temperature"].mean(), incertezza)

print(misurazioni_1_alluminio_forward)