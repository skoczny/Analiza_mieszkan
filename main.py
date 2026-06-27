import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
 
sns.set_theme(style="whitegrid")

np.random.seed(42)

n = 2000
dzielnice = ["Mokotów", "Wola", "Śródmieście", "Praga-Południe", "Ursynów",
             "Bemowo", "Białołęka", "Targówek", "Bielany", "Ochota", "Wilanów"]
multiplikator_dzielnicy = {
    "Mokotów": 1.15, "Wola": 1.10, "Śródmieście": 1.40, "Praga-Południe": 0.90,
    "Ursynów": 1.00, "Bemowo": 0.95, "Białołęka": 0.85, "Targówek": 0.88,
    "Bielany": 0.95, "Ochota": 1.05, "Wilanów": 1.20
}

dzielnica = np.random.choice(dzielnice, n)
metraz = np.clip(np.random.normal(55, 22, n), 18, 180)
pokoje = np.clip(np.round(metraz / 18 + np.random.normal(0, 0.5, n)), 1, 6).astype(int)
pietro = np.random.randint(0, 12, n)
rok_budowy = np.random.choice(
    list(range(1950, 2025)),
    n,
    p=np.linspace(0.5, 2, 75) / np.linspace(0.5, 2, 75).sum()
)
ma_balkon = np.random.choice([True, False], n, p=[0.75, 0.25])
ma_miejsce_parkingowe = np.random.choice([True, False], n, p=[0.45, 0.55])
odleglosc_od_centrum = np.clip(np.random.gamma(2.5, 2.5, n), 0.5, 25)

# Cena za m² zależna od wielu czynników + szum
cena_za_m2 = (
    14000
    * np.array([multiplikator_dzielnicy[d] for d in dzielnica])
    * (1 + 0.005 * (rok_budowy - 1980))
    * (1 - 0.015 * odleglosc_od_centrum)
    * (1 + 0.05 * ma_balkon)
    * (1 + 0.08 * ma_miejsce_parkingowe)
    + np.random.normal(0, 1500, n)
)
cena = (cena_za_m2 * metraz).round(0)

df = pd.DataFrame({
    "id_oferty": range(10001, 10001 + n),
    "dzielnica": dzielnica,
    "metraz_m2": metraz.round(1),
    "liczba_pokoi": pokoje,
    "pietro": pietro,
    "rok_budowy": rok_budowy,
    "ma_balkon": ma_balkon,
    "ma_miejsce_parkingowe": ma_miejsce_parkingowe,
    "odleglosc_od_centrum_km": odleglosc_od_centrum.round(2),
    "cena_pln": cena
})

# Wstrzykujemy outliery i błędy
outlier_idx = np.random.choice(df.index, 30, replace=False)
df.loc[outlier_idx[:10], "cena_pln"] *= np.random.uniform(5, 12, 10)   # absurdalnie drogie (penthousy / błędy)
df.loc[outlier_idx[10:20], "cena_pln"] *= np.random.uniform(0.05, 0.2, 10)  # absurdalnie tanie (błędy / oszustwa)
df.loc[outlier_idx[20:25], "metraz_m2"] = np.random.uniform(300, 600, 5)   # gigantyczne metraże
df.loc[outlier_idx[25:30], "rok_budowy"] = np.random.choice([1800, 1850, 2050, 2099], 5)  # bzdurne daty

df.to_csv("mieszkania_warszawa.csv", index=False)
print(f"Wygenerowano plik 'mieszkania_warszawa.csv' - {len(df)} ofert")



print("CZĘŚĆ 1 - WSTĘPNA EKSPLORACJA")
 
df = pd.read_csv("mieszkania_warszawa.csv")
 
print(f"\nSHAPE: {df.shape}")
print("\nINFO:")
df.info()
print("\nDESCRIBE:")
print(df.describe())
print("\nBRAKI:")
print(df.isnull().sum())
 
# OBSERWACJE:
# 1. cena_pln: min to 3682, max to 12 953 232 - ogromny rozstęp, podejrzane skrajności
# 2. metraz_m2: max to 592.2 m² - absurdalnie duże mieszkanie w Warszawie
# 3. rok_budowy: min to 1800, max to 2099 - bzdurne daty (budynki z przyszłości i z XIX wieku)
# 4. Średnia ceny (894k) jest wyższa od mediany (719k) - sygnał prawostronnej skośności i outlierów
# 5. Brak wartości NaN - dane są kompletne, ale zawierają błędy wartościowe
 
print("\n--- Podejrzane wartości ---")
print(f"cena_pln: min={df['cena_pln'].min()}, max={df['cena_pln'].max()}")
print(f"metraz_m2: max={df['metraz_m2'].max()}")
print(f"rok_budowy: min={df['rok_budowy'].min()}, max={df['rok_budowy'].max()}")
 
 
print("CZĘŚĆ 2 - STATYSTYKI OPISOWE")
 
print("\n--- Statystyki cena_pln ---")
print(f"Średnia:    {df['cena_pln'].mean():,.2f} PLN")
print(f"Mediana:    {df['cena_pln'].median():,.2f} PLN")
print(f"Std:        {df['cena_pln'].std():,.2f} PLN")
print(f"Skewness:   {df['cena_pln'].skew():.2f}")
print(f"Kurtosis:   {df['cena_pln'].kurt():.2f}")
# skewness jest dodatnia (prawostronna skośność) - oznacza to długi ogon w prawo,
# czyli kilka ofert z bardzo wysokimi cenami ciągnie średnią w górę.
# Wysoka kurtoza wskazuje na ciężkie ogony (wartości skrajne).
 

Q1_m = df["metraz_m2"].quantile(0.25)
Q3_m = df["metraz_m2"].quantile(0.75)
IQR_m = Q3_m - Q1_m
print(f"\n--- Metraż: Q1={Q1_m:.1f}, Q3={Q3_m:.1f}, IQR={IQR_m:.1f} ---")
 

print(f"\n--- Liczba unikalnych dzielnic: {df['dzielnica'].nunique()} ---")
print(df["dzielnica"].value_counts())

 

print("CZĘŚĆ 3 - WYKRESY JEDNOWYMIAROWE")
 
# 3.1 Histogram + KDE dla cena_pln i metraz_m2
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
 
sns.histplot(df["cena_pln"], bins=50, kde=True, ax=axes[0])
axes[0].set_title("Rozkład ceny (PLN)")
axes[0].set_xlabel("Cena (PLN)")
 
sns.histplot(df["metraz_m2"], bins=50, kde=True, ax=axes[1])
axes[1].set_title("Rozkład metrażu (m²)")
axes[1].set_xlabel("Metraż (m²)")
 
plt.tight_layout()
plt.savefig("01_histogramy_cena_metraz.png", dpi=150)
plt.close()
print("Zapisano: 01_histogramy_cena_metraz.png")
# ena_pln - widoczna silna prawostronna skośność (długi ogon w prawo)
# metraz_m2 - rozkład zbliżony do normalnego, ale z kilkoma outlierami powyżej 300 m²
 

fig, ax = plt.subplots(figsize=(10, 3))
sns.boxplot(x=df["cena_pln"], ax=ax)
ax.set_title("Boxplot ceny (PLN)")
plt.tight_layout()
plt.savefig("02_boxplot_cena.png", dpi=150)
plt.close()
print("Zapisano: 02_boxplot_cena.png")
# pudełko jest ścieśnione po lewej stronie, a po prawej widać
# bardzo długi wąs i wiele kropek-outlierów. Wskazuje to na silnie skośny rozkład
# z kilkudziesięcioma ofertami o absurdalnie wysokiej cenie.
 

fig, ax = plt.subplots(figsize=(10, 5))
order = df["dzielnica"].value_counts().index
sns.countplot(data=df, x="dzielnica", order=order, ax=ax)
ax.set_title("Liczba ofert w każdej dzielnicy")
ax.set_xlabel("Dzielnica")
ax.set_ylabel("Liczba ofert")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("03_countplot_dzielnice.png", dpi=150)
plt.close()
print("Zapisano: 03_countplot_dzielnice.png")
 

print("CZĘŚĆ 4 - ANALIZA ZALEŻNOŚCI")
 

df_corr = df.copy()
df_corr["ma_balkon"] = df_corr["ma_balkon"].astype(int)
df_corr["ma_miejsce_parkingowe"] = df_corr["ma_miejsce_parkingowe"].astype(int)
corr_matrix = df_corr.select_dtypes(include="number").drop(columns=["id_oferty"]).corr()
 
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
ax.set_title("Macierz korelacji")
plt.tight_layout()
plt.savefig("04_heatmapa_korelacji.png", dpi=150)
plt.close()
print("Zapisano: 04_heatmapa_korelacji.png")
 
# Która zmienna najsilniej koreluje z ceną?
korelacje_z_cena = corr_matrix["cena_pln"].drop("cena_pln").abs().sort_values(ascending=False)
print(f"\nNajsilniejsze korelacje z cena_pln:")
print(korelacje_z_cena)
# metraz_m2 najsilniej koreluje z ceną - im większe mieszkanie, tym droższe
 

fig, ax = plt.subplots(figsize=(12, 6))
sns.scatterplot(data=df, x="metraz_m2", y="cena_pln", hue="dzielnica", alpha=0.6, ax=ax)
ax.set_title("Metraż vs Cena (kolor = dzielnica)")
ax.set_xlabel("Metraż (m²)")
ax.set_ylabel("Cena (PLN)")
ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
plt.tight_layout()
plt.savefig("05_scatter_metraz_cena.png", dpi=150)
plt.close()
print("Zapisano: 05_scatter_metraz_cena.png")
 
df["cena_pln_per_m2"] = df["cena_pln"] / df["metraz_m2"]
 
fig, ax = plt.subplots(figsize=(12, 5))
order_dzielnice = df.groupby("dzielnica")["cena_pln_per_m2"].median().sort_values(ascending=False).index
sns.boxplot(data=df, x="dzielnica", y="cena_pln_per_m2", order=order_dzielnice, ax=ax)
ax.set_title("Cena za m² w podziale na dzielnice")
ax.set_xlabel("Dzielnica")
ax.set_ylabel("Cena za m² (PLN)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("06_boxplot_cena_m2_dzielnice.png", dpi=150)
plt.close()
print("Zapisano: 06_boxplot_cena_m2_dzielnice.png")
 
najdrozsza = df.groupby("dzielnica")["cena_pln_per_m2"].median().idxmax()
print(f"\nNajdroższa dzielnica (mediana ceny za m²): {najdrozsza}")
 
 
print("CZĘŚĆ 5 - DETEKCJA OUTLIERÓW")
 
 
# IQR
def outliers_iqr(series, k=1.5):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    return (series < Q1 - k * IQR) | (series > Q3 + k * IQR)
 
# Z-score
def outliers_zscore(series, prog=3):
    z = stats.zscore(series, nan_policy="omit")
    return np.abs(z) > prog
 
# Modified Z-score (MAD)
def modified_zscore(series):
    mediana = series.median()
    mad = (series - mediana).abs().median()
    return 0.6745 * (series - mediana) / mad
 
def outliers_mod_z(series, prog=3.5):
    return np.abs(modified_zscore(series)) > prog
 
m_iqr = outliers_iqr(df["cena_pln"])
m_z = outliers_zscore(df["cena_pln"])
m_mod = outliers_mod_z(df["cena_pln"])
 
print("\nOutliery w cena_pln")
print(f"IQR (1.5x):            {m_iqr.sum()} outlierów ({m_iqr.mean()*100:.1f}%)")
print(f"Z-score (|z| > 3):     {m_z.sum()} outlierów ({m_z.mean()*100:.1f}%)")
print(f"Mod Z-score (> 3.5):   {m_mod.sum()} outlierów ({m_mod.mean()*100:.1f}%)")
 

m_metraz = outliers_iqr(df["metraz_m2"])
print(f"\n--- Outliery w metraz_m2 (IQR) ---")
print(f"Liczba: {m_metraz.sum()}")
print("\nTop 5 największych metraży:")
print(df.nlargest(5, "metraz_m2")[["id_oferty", "dzielnica", "metraz_m2", "cena_pln"]])
 

bzdurne_lata = df[(df["rok_budowy"] < 1900) | (df["rok_budowy"] > 2026)]
print(f"\n--- Bzdurne rok_budowy (< 1900 lub > 2026) ---")
print(f"Liczba: {len(bzdurne_lata)}")
print(bzdurne_lata[["id_oferty", "dzielnica", "rok_budowy", "cena_pln"]])
 

print("CZĘŚĆ 6 - CZYSZCZENIE OUTLIERÓW")
 

print(f"Przed usunięciem bzdurnych lat: {len(df)}")
df = df[(df["rok_budowy"] >= 1900) & (df["rok_budowy"] <= 2026)]
print(f"Po usunięciu: {len(df)}")
 

p01 = df["cena_pln"].quantile(0.01)
p99 = df["cena_pln"].quantile(0.99)
df["cena_pln_capped"] = df["cena_pln"].clip(lower=p01, upper=p99)
print(f"\nWinsoryzacja cena_pln: cap na [{p01:,.0f}, {p99:,.0f}]")
 

df["cena_pln_log"] = np.log1p(df["cena_pln"])
 
skew_przed = df["cena_pln"].skew()
skew_po = df["cena_pln_log"].skew()
print(f"\nSkewness przed log: {skew_przed:.2f}")
print(f"Skewness po log:    {skew_po:.2f}")
 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["cena_pln"], bins=50, kde=True, ax=axes[0])
axes[0].set_title(f"Cena PLN (skewness: {skew_przed:.2f})")
sns.histplot(df["cena_pln_log"], bins=50, kde=True, ax=axes[1])
axes[1].set_title(f"log(1 + Cena) (skewness: {skew_po:.2f})")
plt.tight_layout()
plt.savefig("07_porownanie_log_transformacji.png", dpi=150)
plt.close()
print("Zapisano: 07_porownanie_log_transformacji.png")

 
print("CZĘŚĆ 7 - WNIOSKI")
 
print("""
NAJWAŻNIEJSZE WNIOSKI Z ANALIZY:
 
1. CENA ZALEŻY GŁÓWNIE OD WIELKOŚCI MIESZKANIA - korelacja metrażu z ceną jest najsilniejsza
   ze wszystkich zmiennych. Im większe mieszkanie, tym droższe.
 
2. ŚRÓDMIEŚCIE JEST NAJDROŻSZE - mediana ceny za m² w Śródmieściu jest najwyższa.
   Najtańsze dzielnice to Białołęka i Targówek (peryferia).
 
3. ROZKŁAD CEN JEST SILNIE SKOŚNY - średnia jest znacząco wyższa od mediany,
   co oznacza że kilka bardzo drogich ofert zawyża średnią. Mediana lepiej
   opisuje "typową" cenę mieszkania.
 
4. ZBIÓR ZAWIERA OUTLIERY I BŁĘDY - znaleziono oferty z absurdalnymi cenami
   (zarówno za drogie jak i za tanie), gigantyczne metraże (300-600 m²) oraz
   bzdurne lata budowy (1800, 2099). Część to błędy danych, część może być
   prawdziwymi luksusowymi ofertami.

""")

print("ANALIZA ZAKOŃCZONA.")