# Ominimo — Pricing Intelligence Engine

**Predvidjamo cene 11 konkurenata. Za svakog korisnika. Pre nego sto postavimo svoju.**

- 541,000 korisnickih profila sa platforme za poredjenje osiguranja
- 11 konkurenata, svaki sa razlicitom pricing strategijom
- Nas model predvidja svaku cenu sa preciznoscu od ~7 EUR

> "To je kao da igras poker i vidis karte protivnika."

---

# Trziste nije monolitno — ima jasne klastere

- 5 osiguravaca (A, B, C, D, F) ima skoro identican pricing (korelacija 0.88-0.93)
- Insurer H je niche igrac: kotira samo 21% korisnika, skoro nikad casco
- 8 od 11 osiguravaca naplacuje VISE za osnovno (MTPL) nego za prosireno osiguranje

![Correlation Heatmap](presentation/01_correlation_heatmap.png)

---

# Tri trzisne prilike za Ominimo

### 1. Pogresno procenjen rizik
14,429 korisnika izgleda rizicno (malo konkurenata ih kvotira) ali zapravo NISU skupi za osiguranje.

### 2. MTPL overpricing
8/11 osiguravaca naplacuje vise za osnovno nego za prosireno osiguranje. Ominimo moze da ponudi fer cenu.

### 3. Prazan casco segment
Insurer H kotira samo 4% za casco. Manje konkurencije = prostor za novog igraca.

![Opportunity Segments](presentation/09_opportunity_segments.png)

---

# Kako Ominimo treba da postavi cene?

**Monte Carlo simulacija: 50,000 korisnika x 500 scenarija x 5 strategija**

| Strategija | Win Rate | Prihod/Korisnik |
|---|---|---|
| Price Leader (uvek najjeftiniji) | 35.7% | 120 EUR |
| Smart Second (izmedju 1. i 2.) | 19.2% | 148 EUR |
| Competition-Reactive | 32.9% | 115 EUR |
| Coverage-Aware | 33.3% | 126 EUR |
| **Selective Challenger** | **31.8%** | **141 EUR na casco** |

**Selective Challenger zaradjuje 17.5% vise po korisniku na najvrednijim polisama.**

![Strategy Comparison](presentation/18_strategy_comparison.png)

---

# Preporuka: ne budi najjeftiniji — budi pametno pozicioniran

### Pravilo 1: Kad se trziste SLAZE (niske razlike u cenama)
Cena = drugi najjeftiniji x 0.995 (rank 2, minimalan popust)

### Pravilo 2: Kad se trziste NE SLAZE (velike razlike u cenama)
Cena = najjeftiniji + 30% razlike do drugog (rank 2, veca marza)

### Pravilo 3: Prilagodi po proizvodu
- MTPL: agresivnije (ulazni proizvod)
- Casco: konzervativnije (zastiti marzu)

```
Insurer A:  ████████████████████  71 EUR      ← najjeftiniji
            └─ gap = 7 EUR
Ominimo:    █████████████████████ 73.10 EUR   ← najjeftiniji + 30% gapa
            └─ ostatak gapa
Insurer B:  ██████████████████████████  78 EUR ← drugi najjeftiniji

Insurer C:  ████████████████████████████████  95 EUR
Insurer D:  ████████████████████████████████████ 115 EUR
```

![Recommended Strategy](presentation/19_recommended_strategy.png)

---

# Sledeci koraci

- Claims podaci za validaciju profitabilnosti
- A/B testiranje sa malim procentom korisnika
- Nedeljno azuriranje modela (trziste se menja 3-7% mesecno)

> Mi ne dajemo Ominimu jednu cenu — dajemo im pricing engine koji se prilagodja svakom korisniku i svakom segmentu.

---

# Metodologija

### Arhitektura: 11 nezavisnih CatBoost modela
- Po jedan model za svakog osiguravaca (A-K)
- Svaki treniran samo na redovima gde je taj osiguravac dao ponudu
- Log-transformisana ciljna promenljiva (log1p/expm1)

### Kljucna odluka: TimeSeriesSplit validacija
| Model | CV MAE | LB MAE | Gap |
|-------|--------|--------|-----|
| CatBoost KFold | 5.67 | 7.45 | +31% (nepouzdan) |
| XGBoost KFold | 6.72 | 8.93 | +33% (nepouzdan) |
| **CatBoost TimeSeriesSplit** | **7.73** | **7.50** | **-2.9% (pouzdan)** |

### Finalni model: Ensemble 4 modela
- 3x CatBoost TS d6 (razliciti seed-ovi) + 1x CatBoost TS d8
- Seed averaging smanjuje varijansu bez povecanja biasa
- **Finalni LB rezultat: 7.40 MAE**

### 177 feature-a
- Driver: starost, claim_free_years, bonus-malus sistem
- Vehicle: vrednost, snaga, tezina, starost, inspekcija
- Coverage: tip pokrica, frekvencija placanja
- Location: opstina, kriminal, urbana kategorija
- Deductibles: cross-insurer agregati, miss_pattern

---

# Hvala! Pitanja?

**Tim: Naziv**
**Rezultat: 7.40 MAE (6. mesto na public leaderboard)**
