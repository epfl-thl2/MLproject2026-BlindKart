from pathlib import Path
import pandas as pd

# Charge data.csv sans ligne d'en-tête (colonne 0 = image, colonne 1 = steer)
csv_path = Path(__file__).parent / "data.csv"
df = pd.read_csv(csv_path, header=None)

seuil = 0.1
steer = df[1]

gauche = (steer < -seuil).sum()
droite = (steer > seuil).sum()
tout_droit = ((steer >= -seuil) & (steer <= seuil)).sum()

print(f"Gauche : {gauche} | Tout droit : {tout_droit} | Droite : {droite}")
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(Path(__file__).parent / "data.csv", header=None)
df[1].hist(bins=50)
plt.title("Distribution des valeurs de steer")
plt.xlabel("Steer (-1 = gauche, 1 = droite)")
plt.ylabel("Nombre d'images")
plt.show()
