# Public-Transport_v/s_Pollution_Data_Analysis
> A comprehensive Python-based data analysis project investigating the relationship between public transport usage and urban air pollution levels across four city zones over multiple years.

---

## 📋 Table of Contents

| # | Section |
|---|---------|
| 1 | [Aim](#1-aim) |
| 2 | [Objectives](#2-objectives) |
| 3 | [Theory & Code Explanation](#3-theory--code-explanation) |
| &nbsp;&nbsp;3.1 | [Libraries & Setup](#31-libraries--setup) |
| &nbsp;&nbsp;3.2 | [Variables](#32-variables) |
| &nbsp;&nbsp;3.3 | [Data Loading & Inspection](#33-data-loading--initial-inspection) |
| &nbsp;&nbsp;3.4 | [Data Cleaning & Feature Engineering](#34-data-cleaning--feature-engineering) |
| &nbsp;&nbsp;3.5 | [Exploratory Data Analysis](#35-exploratory-data-analysis-eda) |
| &nbsp;&nbsp;3.6 | [Statistical Analysis](#36-statistical-analysis) |
| &nbsp;&nbsp;3.7 | [Time-Series & Trend Analysis](#37-time-series--trend-analysis) |
| 4 | [Conclusion](#4-conclusion) |

---

## 1. Aim

To **quantify the relationship between public transport usage and urban air quality** by statistically analysing trip data, pollutant concentrations (PM2.5, NO2), and Air Quality Index (AQI) readings across multiple city zones — and to determine whether increasing public transport share measurably reduces pollution levels.

---

## 2. Objectives

1. **To examine the distribution and central tendency of key pollution indicators** (PM2.5, NO2, AQI) across different city zones (Industrial, Downtown, Residential, Suburbs), and identify zones that are most and least affected by air pollution.

2. **To statistically measure the correlation and regression relationship** between the share of public transport trips and AQI, thereby determining whether higher public transport adoption is associated with reduced pollution — and to what extent environmental controls (temperature, rainfall) act as confounding variables.

3. **To analyse seasonal and year-over-year pollution trends** across city zones, identifying which seasons and years show peak pollution levels, and using these trends to derive policy-relevant insights for urban transport planning and environmental regulation.

---

## 3. Theory & Code Explanation

### 3.1 Libraries & Setup

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')
```

**What each library does:**

| Library | Purpose |
|---------|---------|
| `pandas` | Tabular data manipulation — loading CSVs, groupby, aggregation, date handling |
| `numpy` | Numerical operations — Pearson correlation (`np.corrcoef`), polynomial fitting (`np.polyfit`), array operations |
| `matplotlib.pyplot` | Core plotting engine — histograms, bar charts, scatter plots, line charts |
| `matplotlib.dates` | Proper formatting of date-axis ticks on time-series plots |
| `matplotlib.ticker` | Custom tick locator (e.g., `MaxNLocator` to force integer year labels) |
| `matplotlib.gridspec` | Fine-grained subplot layout control using a grid system |
| `warnings` | Suppresses non-critical library warnings to keep output clean |

**Plot styling** is set globally using `plt.rcParams.update()`:
- `figure.dpi: 120` — higher resolution plots
- `axes.spines.top/right: False` — removes the top and right border lines for a cleaner look
- `axes.grid: True` with `grid.alpha: 0.3` — light gridlines for readability
- `font.size: 11` — consistent base font size

**Zone colour palette** (`ZONE_COLORS`) assigns a consistent colour to each city zone across all plots:
- Industrial → Red (`#E24B4A`)
- Downtown → Blue (`#378ADD`)
- Residential → Green (`#1D9E75`)
- Suburbs → Orange (`#BA7517`)

---

### 3.2 Variables

| Variable Type | Column(s) | Description |
|---------------|-----------|-------------|
| **Independent** | `Public_Transport_Trips`, `Private_Vehicle_Trips`, `City_Zone` | Factors hypothesised to *cause* changes in pollution |
| **Dependent** | `PM2_5_Level`, `NO2_Level`, `Air_Quality_Index` | Pollution outcomes being *measured and predicted* |
| **Control** | `Temperature_C`, `Rainfall_mm`, `Avg_Commute_Time_Mins` | External factors accounted for to isolate transport's effect on pollution |

---

### 3.3 Data Loading & Initial Inspection

```python
df = pd.read_csv('public_transport_vs_pollution.csv', parse_dates=['Date'])

print(f'Shape: {df.shape}')
print(f'Date range: {df.Date.min().date()} → {df.Date.max().date()}')
print(f'City zones: {sorted(df.City_Zone.unique())}')
df.head()
```

- `parse_dates=['Date']` — converts the `Date` column to `datetime64` for time-series operations.
- `df.shape` — reveals the number of rows and columns.
- `df.describe().round(2)` — five-number summary to flag potential outliers or data errors.

---

### 3.4 Data Cleaning & Feature Engineering

```python
df['Year']  = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Month_Name'] = df['Date'].dt.strftime('%b')
df['Season'] = df['Month'].map({
    12:'Winter', 1:'Winter', 2:'Winter',
    3:'Spring',  4:'Spring', 5:'Spring',
    6:'Summer',  7:'Summer', 8:'Summer',
    9:'Autumn', 10:'Autumn',11:'Autumn'
})

df['Total_Trips'] = df['Public_Transport_Trips'] + df['Private_Vehicle_Trips']
df['PT_Share']    = df['Public_Transport_Trips'] / df['Total_Trips'] * 100
```

**PT Share (%)** is the key engineered feature — normalising raw trip counts into a 0–100% share makes cross-zone and cross-time comparisons fair.

```python
bins   = [0, 50, 100, 150, 200, 300, 500]
labels = ['Good','Moderate','Unhealthy(Sensitive)','Unhealthy','Very Unhealthy','Hazardous']
```

---

### 3.5 Exploratory Data Analysis (EDA)

Zone-wise aggregation using `groupby`:

```python
df.groupby('City_Zone')[['PM2_5_Level','NO2_Level','Air_Quality_Index']].agg(['mean','median','std']).round(2)
```

#### Scatter Plot — PT Share vs AQI by Zone

```python
m, b = np.polyfit(sub['PT_Share'], sub['Air_Quality_Index'], 1)
r = np.corrcoef(sub['PT_Share'], sub['Air_Quality_Index'])[0,1]
```

- `np.polyfit(..., 1)` — fits a straight line via Ordinary Least Squares; negative slope confirms higher PT share → lower AQI.
- `np.corrcoef()` — computes Pearson correlation `r`; values near -1 = strong negative correlation.

---

### 3.6 Statistical Analysis

ANOVA F-test to check whether AQI differences across zones are statistically significant (p < 0.05).

---

### 3.7 Time-Series & Trend Analysis

#### Seasonal Pollution Patterns

```python
season_order = ['Spring','Summer','Autumn','Winter']
seasonal = df.groupby('Season')[['PM2_5_Level','NO2_Level','Air_Quality_Index']].mean().reindex(season_order)
```

AQI is divided by 5 before plotting alongside PM2.5 and NO2 to keep all metrics on a comparable visual scale.

**Key insight:** Pollution peaks in Winter due to **temperature inversion** trapping particulates near the surface.

#### Year-over-Year AQI by Zone

```python
yoy = df.groupby(['Year','City_Zone'])['Air_Quality_Index'].mean().unstack()
ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
```

`.unstack()` pivots `City_Zone` into columns — ideal for multi-line plotting with `ZONE_COLORS`.

---

## 4. Conclusion

1. **Negative Correlation (PT Share ↑ → AQI ↓):** All zones show weak-to-moderate negative Pearson correlation (|r| < 0.5), confirming the trend but highlighting confounding variables (rainfall, temperature, industrial activity).

2. **Significant Zone Differences (ANOVA p < 0.05):** Industrial zones record the highest PM2.5, NO2, and AQI; Residential zones the lowest.

3. **Regression Slope:** A 1% rise in PT share corresponds to a measurable AQI decrease, though low R² values confirm air quality is a **multivariable problem**.

4. **Winter = Most Polluted Season:** Temperature inversion traps particulates; Summer benefits from convective mixing and rainfall.

5. **Year-over-Year:** Industrial zones show the least improvement; Residential zones benefit most from transport policy changes.

### Policy Implications

> **Shifting commuters from private vehicles to public transport is beneficial — especially in Downtown and Residential zones.** Industrial zone pollution requires **industrial regulation**, not just transport policy. A combined approach — expanding public transport, enforcing emission caps, and increasing urban green cover — addresses the multi-causal nature of urban air pollution most effectively.

---

