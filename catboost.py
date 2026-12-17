import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error, r2_score

# wczytanie danych i wstępna filtracja
file_path = 'C:/Users/PC/Desktop/bmw/dane_finalne.xlsx'
df = pd.read_excel(file_path, dtype=str)
df.columns = df.columns.str.strip()

def clean_hard(x):
    if pd.isna(x) or x == 'nan':
        return None
    return ''.join([c for c in str(x) if c.isdigit()])

cols_to_clean = ['Cena', 'Moc', 'Pojemność', 'Rocznik', 'Przebieg']
for col in cols_to_clean:
    df[col] = pd.to_numeric(df[col].apply(clean_hard), errors='coerce')

df = df.dropna(subset=['Cena', 'Moc', 'Pojemność', 'Rocznik', 'Przebieg'])
df = df[(df['Cena'] >= 90000) & (df['Cena'] <= 1000000)]
df = df[(df['Moc'] > 50)]

mask_nowe = df['Stan'].astype(str).str.strip().str.lower().isin(['nowe', 'nowy'])
df = df[(df['Przebieg'] > 1000) | ((df['Przebieg'] <= 1000) & mask_nowe)]

identyfikatory_auta = ['Cena', 'Moc', 'Pojemność', 'Rocznik', 'Przebieg', 'Seria/Model']
df = df.drop_duplicates(subset=identyfikatory_auta).reset_index(drop=True)

# inżynieria cech wraz z wyciąganiem z nazw wersji sportowych
AKTUALNY_ROK = 2026
df['Wiek'] = AKTUALNY_ROK - df['Rocznik']
df['Przebieg_Roczny'] = df['Przebieg'] / (df['Wiek'] + 0.5)
df['Moc_Z_Pojemnosci'] = df['Moc'] / (df['Pojemność'] + 1)

def parse_seria_main(val):
    if pd.isna(val) or val == 'Brak danych':
        return 'Brak'
    val_str = str(val).strip()
    if val_str.lower().startswith('seria'):
        parts = val_str.split(' ')
        return ' '.join(parts[:2]) if len(parts) >= 2 else parts[0]
    match = re.match(r'^([A-Za-z]\d|\d{3}|M\d?)', val_str, re.IGNORECASE)
    return match.group(0).upper() if match else val_str.split(' ')[0]

# pełne modele M (M2-M8, XM, X3M-X6M), bez np. X4 M M40i i X5 M Sport
def parse_is_m_true(val):
    if pd.isna(val):
        return 0
    s = str(val).strip()
    pattern = r'(?:\bM[234568]\b|\bXM\b|\bX[3-6][\s-]?M\b(?!\s*(?:M\d{2,3}|[-–]?\s*sport|[-–]?\s*pakiet)))'
    return 1 if re.search(pattern, s, re.IGNORECASE) else 0

# jakiekolwiek M w nazwie (pakiety, M Performance, pełne M)
def parse_has_any_m(val):
    if pd.isna(val):
        return 0
    pattern = r'(\bM\b|\bM\d{1,3}|\bX[3-6][\s-]?M\b|\bXM\b|\bM[\s-]?(sport|pakiet|edition|competition)\b)'
    return 1 if re.search(pattern, str(val).strip(), re.IGNORECASE) else 0

df['Seria_Main'] = df['Seria/Model'].apply(parse_seria_main)
df['Is_M_Power'] = df['Seria/Model'].apply(parse_is_m_true)
df['Is_M_Badge'] = df['Seria/Model'].apply(parse_has_any_m)
df['Is_xDrive'] = df['Seria/Model'].astype(str).str.contains('xDrive', case=False).astype(int)
df['Is_Electric_Hybrid'] = df['Typ paliwa'].astype(str).str.contains('hybryda|elektryczny', case=False).astype(int)

# filtracja domenowa żeby odrzucić ogłoszenia będące cesją lub leasingiem
def filter_bmw_market_rules(df_in):
    df_tmp = df_in.copy()

    seg_entry = ['Seria 1', 'Seria 2', 'X1', 'X2', 'iX1', 'iX2']
    seg_mid = ['Seria 3', 'Seria 4', 'X3', 'X4', 'Z4', 'i4']
    seg_upper = ['Seria 5', 'Seria 6', 'X5', 'i5', 'iX']
    seg_luxury = ['Seria 7', 'Seria 8', 'X6', 'X7', 'XM', 'i7']

    is_m_true = df_tmp['Is_M_Power'] == 1
    is_seria_entry = df_tmp['Seria_Main'].isin(seg_entry)
    is_seria_mid = df_tmp['Seria_Main'].isin(seg_mid)
    is_seria_upper = df_tmp['Seria_Main'].isin(seg_upper)
    is_seria_luxury = df_tmp['Seria_Main'].isin(seg_luxury)

    r_entry = is_seria_entry & (
        ((df_tmp['Wiek'] <= 1) & (df_tmp['Cena'] < 120000)) |
        ((df_tmp['Wiek'] == 2) & (df_tmp['Cena'] < 95000))
    )
    r_mid = is_seria_mid & (
        ((df_tmp['Wiek'] <= 1) & (df_tmp['Cena'] < 155000)) |
        ((df_tmp['Wiek'].between(2, 3)) & (df_tmp['Cena'] < 115000))
    )
    r_upper = is_seria_upper & (
        ((df_tmp['Wiek'] <= 1) & (df_tmp['Cena'] < 220000)) |
        ((df_tmp['Wiek'].between(2, 3)) & (df_tmp['Cena'] < 150000)) |
        ((df_tmp['Wiek'].between(4, 5)) & (df_tmp['Cena'] < 115000))
    )
    r_luxury = is_seria_luxury & (
        ((df_tmp['Wiek'] <= 1) & (df_tmp['Cena'] < 310000)) |
        ((df_tmp['Wiek'].between(2, 3)) & (df_tmp['Cena'] < 230000)) |
        ((df_tmp['Wiek'].between(4, 5)) & (df_tmp['Cena'] < 160000)) |
        ((df_tmp['Wiek'].between(6, 7)) & (df_tmp['Cena'] < 115000))
    )
    r_m_true = is_m_true & (
        ((df_tmp['Wiek'] <= 1) & (df_tmp['Cena'] < 320000)) |
        ((df_tmp['Wiek'].between(2, 3)) & (df_tmp['Cena'] < 240000)) |
        ((df_tmp['Wiek'].between(4, 5)) & (df_tmp['Cena'] < 170000)) |
        ((df_tmp['Wiek'].between(6, 8)) & (df_tmp['Cena'] < 120000))
    )
    r_fallback_new = (df_tmp['Wiek'] <= 1) & (df_tmp['Moc'] >= 300) & (df_tmp['Cena'] < 200000)

    mask_drop = r_entry | r_mid | r_upper | r_luxury | r_m_true | r_fallback_new
    print(f"Odrzucono wg reguł domenowych (potencjalne cesje/odstępne): {mask_drop.sum()} ogłoszeń")
    print(f"Liczba ogłoszeń z Is_M_Power = 1 po filtracji: {(~mask_drop & is_m_true).sum()}")

    return (
        df_tmp[~mask_drop].reset_index(drop=True),
        df_tmp[mask_drop].reset_index(drop=True)
    )

df, df_odrzucone = filter_bmw_market_rules(df)

cols_cat = [
    'Typ sprzedawcy', 'Kraj pochodzenia', 'Typ skrzyni', 'Typ nadwozia',
    'Typ paliwa', 'Generacja', 'Seria/Model', 'Stan', 'Seria_Main'
]
for col in cols_cat:
    df[col] = df[col].fillna('Brak danych').astype(str)

features_base = [
    'Typ sprzedawcy', 'Kraj pochodzenia', 'Typ skrzyni', 'Typ nadwozia',
    'Typ paliwa', 'Generacja', 'Seria/Model', 'Stan', 'Seria_Main',
    'Wiek', 'Rocznik', 'Moc', 'Pojemność', 'Przebieg',
    'Is_M_Power', 'Is_M_Badge', 'Is_xDrive', 'Is_Electric_Hybrid',
    'Przebieg_Roczny', 'Moc_Z_Pojemnosci'
]
cat_features = cols_cat

X = df[features_base].copy()
y = df['Cena'].values
y_log = np.log(y)

# walidacja krzyżowa
kf = KFold(n_splits=5, shuffle=True, random_state=42)

metrics = {
    'Train_MAPE': [], 'Val_MAPE': [],
    'Train_R2': [], 'Val_R2': [],
    'Train_MAE': [], 'Val_MAE': [],
    'Train_RMSE': [], 'Val_RMSE': []
}

oof_y_true = []
oof_y_pred = []
oof_is_m = []
oof_shap_list = []
oof_X_list = []

print("==================================================")
print("  URUCHAMIAM WALIDACJĘ KRZYŻOWĄ: CATBOOST + OOF SHAP")
print("==================================================")

for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_log), 1):
    X_tr, X_val = X.iloc[train_idx].copy(), X.iloc[val_idx].copy()
    y_tr_log, y_val_log = y_log[train_idx], y_log[val_idx]
    y_tr_real, y_val_real = y[train_idx], y[val_idx]

    sredni_przebieg_rocznika = X_tr.groupby('Rocznik')['Przebieg'].mean().to_dict()
    glob_przebieg = X_tr['Przebieg'].mean()
    X_tr['Odchylenie_Przebiegu'] = X_tr['Przebieg'] - X_tr['Rocznik'].map(sredni_przebieg_rocznika).fillna(glob_przebieg)
    X_val['Odchylenie_Przebiegu'] = X_val['Przebieg'] - X_val['Rocznik'].map(sredni_przebieg_rocznika).fillna(glob_przebieg)

    srednia_moc_serii = X_tr.groupby('Seria_Main')['Moc'].mean().to_dict()
    glob_moc = X_tr['Moc'].mean()
    X_tr['Stosunek_Mocy_Do_Serii'] = X_tr['Moc'] / X_tr['Seria_Main'].map(srednia_moc_serii).fillna(glob_moc)
    X_val['Stosunek_Mocy_Do_Serii'] = X_val['Moc'] / X_val['Seria_Main'].map(srednia_moc_serii).fillna(glob_moc)

    features_final = features_base + ['Odchylenie_Przebiegu', 'Stosunek_Mocy_Do_Serii']

    cb = CatBoostRegressor(
        iterations=1500,
        depth=6,
        learning_rate=0.03,
        l2_leaf_reg=7.0,
        random_strength=1.0,
        subsample=0.8,
        cat_features=cat_features,
        logging_level='Silent',
        random_seed=42
    )

    cb.fit(X_tr[features_final], y_tr_log)

    pred_tr_real = np.exp(cb.predict(X_tr[features_final]))
    pred_val_real = np.exp(cb.predict(X_val[features_final]))

    oof_y_true.extend(y_val_real)
    oof_y_pred.extend(pred_val_real)
    oof_is_m.extend(X_val['Is_M_Power'].values)

    # shap na każdej fałdzie walidacyjnej
    explainer = shap.TreeExplainer(cb)
    oof_shap_list.append(explainer.shap_values(X_val[features_final]))
    oof_X_list.append(X_val[features_final].copy())

    metrics['Train_MAPE'].append(mean_absolute_percentage_error(y_tr_real, pred_tr_real))
    metrics['Val_MAPE'].append(mean_absolute_percentage_error(y_val_real, pred_val_real))
    metrics['Train_R2'].append(r2_score(y_tr_real, pred_tr_real))
    metrics['Val_R2'].append(r2_score(y_val_real, pred_val_real))
    metrics['Train_MAE'].append(mean_absolute_error(y_tr_real, pred_tr_real))
    metrics['Val_MAE'].append(mean_absolute_error(y_val_real, pred_val_real))
    metrics['Train_RMSE'].append(np.sqrt(mean_squared_error(y_tr_real, pred_tr_real)))
    metrics['Val_RMSE'].append(np.sqrt(mean_squared_error(y_val_real, pred_val_real)))

    print(f"Fałda {fold}/5 | Train MAPE: {metrics['Train_MAPE'][-1]:.2%} | Val MAPE: {metrics['Val_MAPE'][-1]:.2%} | Val R2: {metrics['Val_R2'][-1]:.4f}")

avg_tr_mae = np.mean(metrics['Train_MAE'])
avg_va_mae = np.mean(metrics['Val_MAE'])
avg_tr_rmse = np.mean(metrics['Train_RMSE'])
avg_va_rmse = np.mean(metrics['Val_RMSE'])

# ewaluacja modelu
print("\n--- PODSUMOWANIE CATBOOST ---")
print(f"Średni Train MAPE: {np.mean(metrics['Train_MAPE']):.2%} | Val MAPE: {np.mean(metrics['Val_MAPE']):.2%}")
print(f"Średni Train R2:   {np.mean(metrics['Train_R2']):.4f} | Val R2:   {np.mean(metrics['Val_R2']):.4f}")
print(f"Średni Train MAE:  {avg_tr_mae:,.2f} PLN | Val MAE:  {avg_va_mae:,.2f} PLN (wzrost o {(avg_va_mae/avg_tr_mae - 1):.1%})")
print(f"Średni Train RMSE: {avg_tr_rmse:,.2f} PLN | Val RMSE: {avg_va_rmse:,.2f} PLN (wzrost o {(avg_va_rmse/avg_tr_rmse - 1):.1%})")
print(f"Stosunek RMSE/MAE: Train = {avg_tr_rmse/avg_tr_mae:.2f} | Val = {avg_va_rmse/avg_va_mae:.2f}")

# analiza błędów out-of-fold i podział na M-Power
oof_y_true = np.array(oof_y_true)
oof_y_pred = np.array(oof_y_pred)
oof_is_m = np.array(oof_is_m)
residuals = oof_y_true - oof_y_pred
abs_pct_errors = np.abs(residuals / oof_y_true) * 100

print("\n--- ROZKŁAD BŁĘDÓW PROCENTOWYCH (WALIDACJA OUT-OF-FOLD) ---")
for prog in [10, 15, 20, 30]:
    pct_below = np.mean(abs_pct_errors < prog) * 100
    print(f"Predykcje z błędem < {prog}%: {pct_below:.2f}%")

print("\n--- MAPE WG SEGMENTU (OUT-OF-FOLD) ---")
for flag, nazwa in [(0, 'Standardowe BMW (Is_M_Power = 0)'), (1, 'Pełne M-Power / XM / X3M-X6M (Is_M_Power = 1)')]:
    mask = oof_is_m == flag
    seg_mape = mean_absolute_percentage_error(oof_y_true[mask], oof_y_pred[mask])
    print(f"{nazwa}: n={mask.sum()} | MAPE = {seg_mape:.2%}")

# wykres reszt
plt.figure(figsize=(10, 6))
sns.scatterplot(x=oof_y_pred, y=residuals, alpha=0.4, edgecolor=None)
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.title('Wykres reszt (Residuals vs Predicted) - Analiza heteroskedastyczności')
plt.xlabel('Przewidywana cena (PLN)')
plt.ylabel('Reszty: Cena rzeczywista - Cena przewidywana (PLN)')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig('wykres_reszt_heteroskedastycznosc.png', dpi=300)
plt.show()

# analiza shap z wszystkich 5 fałd
all_shap = np.vstack(oof_shap_list)
all_X = pd.concat(oof_X_list, ignore_index=True)

plt.figure(figsize=(10, 8))
shap.summary_plot(all_shap, all_X, show=False)
plt.title('SHAP Summary Plot (Out-of-Fold, 5-Fold CV) - Wpływ cech na wycenę BMW (log ceny)', pad=20)
plt.tight_layout()
plt.savefig('shap_summary_catboost_oof.png', dpi=300, bbox_inches='tight')
plt.show()

# rozkład kluczowych zmiennych
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

zmienne_do_rozkladu = [
    ('Cena', 'Rozkład Ceny (PLN)', '#1f77b4'),
    ('Przebieg', 'Rozkład Przebiegu (km)', '#ff7f0e'),
    ('Wiek', 'Rozkład Wieku pojazdu (lata)', '#2ca02c')
]

for ax, (col, title, color) in zip(axes, zmienne_do_rozkladu):
    sns.histplot(df[col], bins=30, kde=True, ax=ax, color=color)
    ax.axvline(df[col].median(), color='red', linestyle='--', label=f'Mediana: {df[col].median():,.0f}')
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel('Liczba ogłoszeń')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.savefig('rozklad_zmiennych_bmw.png', dpi=300)
plt.show()

# analizy biznesowe
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

deprecjacja = df[df['Wiek'] <= 12].groupby(['Wiek', 'Is_M_Power'])['Cena'].median().reset_index()
deprecjacja['Wersja'] = deprecjacja['Is_M_Power'].map({0: 'Standardowe BMW', 1: 'Wersje M / M-Power'})

sns.lineplot(data=deprecjacja, x='Wiek', y='Cena', hue='Wersja', marker='o', linewidth=2.5, ax=axes[0])
axes[0].set_title('Krzywa utraty wartości: Mediana ceny wg wieku pojazdu')
axes[0].set_xlabel('Wiek pojazdu (lata)')
axes[0].set_ylabel('Mediana ceny (PLN)')
axes[0].grid(True, linestyle=':', alpha=0.6)

sns.boxplot(data=df, x='Typ sprzedawcy', y='Cena', ax=axes[1], showfliers=False, palette='Set2')
axes[1].set_title('Rozkład cen wg typu sprzedawcy (bez wartości skrajnych)')
axes[1].set_xlabel('Typ sprzedawcy')
axes[1].set_ylabel('Cena (PLN)')
axes[1].grid(True, linestyle=':', alpha=0.6)

plt.tight_layout()
plt.savefig('analiza_biznesowa_bmw.png', dpi=300)
plt.show()
