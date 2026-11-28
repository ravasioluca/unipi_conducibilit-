import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

for measurement_series in os.listdir("raw_data"):
    if measurement_series == "misurazioni_1_alluminio":
        sub_dirs = sorted(os.listdir(f"raw_data/{measurement_series}"), key = int)
        print(sub_dirs)

        counter = 0

        for measurement in sub_dirs:
            print(f"raw_data/{measurement_series}/{measurement}/data.csv")
            dataframe = pd.read_csv(f"raw_data/{measurement_series}/{measurement}/data.csv", 
                                    comment="#", names=["pin", "time", "temperature"])

            

            pin0 = dataframe[dataframe["pin"]==0]
            pin1 = dataframe[dataframe["pin"]==1]

            try:
                os.mkdir(f"wrangled_data/{measurement_series}")
            except:
                pass

            for pin in (pin0, pin1):
                print(">>> ", max(pin["temperature"]) - min(pin["temperature"]))

                if (max(pin["temperature"]) - min(pin["temperature"])) < 0.36 or (pin["temperature"].std() / np.sqrt(len(pin["temperature"]))) <  0.01:
                    pin.to_csv(f"wrangled_data/{measurement_series}/pin{pin['pin'].values[0]}_{counter}.csv")
                else:
                    plt.plot(pin["time"], pin["temperature"])
                    plt.show()

                    anwser = input("What percentual of the data shall we keep, boss? (0-1) ")
                    flag = anwser[-1] == "i"
                    anwser = float(anwser.rstrip("i"))

                    percent = 1
                    percent *= anwser
                    lenght = len(pin["time"])

                    while(anwser != 1 and flag!=True):
                        
                        index = int(lenght*percent)

                        plt.plot(pin["time"][lenght - index:], pin["temperature"][lenght - index:])
                        plt.title(f"selezione: {int(percent*100)}")
                        plt.show()

                        anwser = input("What percentual of the data shall we keep, boss? (0-1) ")
                        flag = anwser[-1] == "i"
                        anwser = float(anwser.rstrip("i"))
                        percent *= anwser

                    print(pin["pin"].values)
                    index = int(lenght*percent)
                    pin.loc[lenght - index:].to_csv(f"wrangled_data/{measurement_series}/pin{pin['pin'].values[0]}_{counter}.csv")
                counter += 1


