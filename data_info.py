from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


samples_dir = Path("TensorKart/samples")
threashold = 0.2 #according to deadzone  or 0.2 according to graph

total_left = 0
total_right = 0
total_straight = 0


for csv_path in samples_dir.glob("*/data.csv"):
    file = csv_path.parent.name
    df = pd.read_csv(csv_path, header=None)
    steer = df[1]

    g = (steer < -threashold).sum()
    d = (steer > threashold).sum()
    t = ((steer >= -threashold) & (steer <= threashold)).sum()

    print(f"{file:15} -> Left: {g} | Straight: {t} | Right: {d}")

    total_left += g
    total_right += d
    total_straight += t

total =   total_straight + total_left + total_right
print("-" * 50)
print(f"TOTAL           -> Left: {total_left} | Straight: {total_straight} | Right: {total_right}")
print(f"TOTAL in %      -> Left: {round(total_left/total,2)} | Straight: {round(total_straight/total,2)} | Right: {round(total_right/total,2)}")
print(f"TOTAL of TOTAL  -> {total}")

datas = []
race_name = []

for csv_path in Path("TensorKart/samples").glob("*/data.csv"):
    df = pd.read_csv(csv_path, header=None)
    datas.append(df[1])
    race_name.append(csv_path.parent.name)


plt.hist(datas, bins=50, stacked=True, label=race_name)
plt.axvline(threashold)
plt.axvline(-threashold)
plt.title("Steer distribution according to race")
plt.xlabel("Steer")
plt.ylabel("Number of samples")
plt.legend()
plt.show()


