import pandas as pd
import numpy as np
import re
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, mean_absolute_error, r2_score

#wczytanie danych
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

#inżynieria cech oraz wyciąganie rekordów sportowych z nazw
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

def parse_is_m_true(val):
    if pd.isna(val):
        return 0
    s = str(val).strip()
    pattern = r'(?:\bM[234568]\b|\bXM\b|\bX[3-6][\s-]?M\b(?!\s*(?:M\d{2,3}|[-–]?\s*sport|[-–]?\s*pakiet)))'
    return 1 if re.search(pattern, s, re.IGNORECASE) else 0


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

#filtr cenowy aby odsiać oferty leasingowe i cesje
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

X = df[features_base].copy()
y = df['Cena'].values
y_log = np.log(y)

#walidacja krzyżowa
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

#trening i ewaluacja modelu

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

    X_tr_clean = X_tr[features_final]
    y_tr_log_clean = y_tr_log
    y_tr_real_clean = y_tr_real

    rf_pipeline = Pipeline([
        ('encoder', TargetEncoder(categories='auto', smooth="auto", cv=5, random_state=42)),
        ('rf', RandomForestRegressor(
            n_estimators=400,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features=0.6,
            bootstrap=True,
            max_samples=0.8,
            random_state=42,
            n_jobs=-1
        ))
    ])

    rf_pipeline.fit(X_tr_clean, y_tr_log_clean)

    pred_tr_real = np.exp(rf_pipeline.predict(X_tr_clean))
    pred_val_real = np.exp(rf_pipeline.predict(X_val[features_final]))

    oof_y_true.extend(y_val_real)
    oof_y_pred.extend(pred_val_real)
    oof_is_m.extend(X_val['Is_M_Power'].values)

    metrics['Train_MAPE'].append(mean_absolute_percentage_error(y_tr_real_clean, pred_tr_real))
    metrics['Val_MAPE'].append(mean_absolute_percentage_error(y_val_real, pred_val_real))
    metrics['Train_R2'].append(r2_score(y_tr_real_clean, pred_tr_real))
    metrics['Val_R2'].append(r2_score(y_val_real, pred_val_real))
    metrics['Train_MAE'].append(mean_absolute_error(y_tr_real_clean, pred_tr_real))
    metrics['Val_MAE'].append(mean_absolute_error(y_val_real, pred_val_real))
    metrics['Train_RMSE'].append(np.sqrt(mean_squared_error(y_tr_real_clean, pred_tr_real)))
    metrics['Val_RMSE'].append(np.sqrt(mean_squared_error(y_val_real, pred_val_real)))

    print(f"Fałda {fold}/5 | Train MAPE: {metrics['Train_MAPE'][-1]:.2%} | Val MAPE: {metrics['Val_MAPE'][-1]:.2%} | Val R2: {metrics['Val_R2'][-1]:.4f}")

mean_tr_mae = np.mean(metrics['Train_MAE'])
mean_val_mae = np.mean(metrics['Val_MAE'])
mean_tr_rmse = np.mean(metrics['Train_RMSE'])
mean_val_rmse = np.mean(metrics['Val_RMSE'])

mae_diff_pct = ((mean_val_mae - mean_tr_mae) / mean_tr_mae) * 100
rmse_diff_pct = ((mean_val_rmse - mean_tr_rmse) / mean_tr_rmse) * 100

print("\n--- PODSUMOWANIE ULEPSZONEGO RANDOM FOREST ---")
print(f"Średni Train MAPE: {np.mean(metrics['Train_MAPE']):.2%} | Val MAPE: {np.mean(metrics['Val_MAPE']):.2%}")
print(f"Średni Train R2:   {np.mean(metrics['Train_R2']):.4f} | Val R2:   {np.mean(metrics['Val_R2']):.4f}")
print(f"Średni Train MAE:  {mean_tr_mae:,.2f} PLN | Val MAE:  {mean_val_mae:,.2f} PLN (wzrost o {mae_diff_pct:.1f}%)")
print(f"Średni Train RMSE: {mean_tr_rmse:,.2f} PLN | Val RMSE: {mean_val_rmse:,.2f} PLN (wzrost o {rmse_diff_pct:.1f}%)")
print(f"Stosunek RMSE/MAE: Train = {mean_tr_rmse / mean_tr_mae:.2f} | Val = {mean_val_rmse / mean_val_mae:.2f}")

#rozklad blędow procentowych
oof_y_true = np.array(oof_y_true)
oof_y_pred = np.array(oof_y_pred)
oof_is_m = np.array(oof_is_m)
abs_pct_errors = np.abs((oof_y_true - oof_y_pred) / oof_y_true) * 100

print("\n--- ROZKŁAD BŁĘDÓW PROCENTOWYCH (OUT-OF-FOLD) ---")
for prog in [10, 15, 20, 30]:
    print(f"Predykcje z błędem < {prog}%: {np.mean(abs_pct_errors < prog) * 100:.2f}%")

print("\n--- MAPE WG SEGMENTU (OUT-OF-FOLD) ---")
for flag, nazwa in [(0, 'Standardowe BMW (Is_M_Power = 0)'), (1, 'Pełne M-Power / XM / X3M-X6M (Is_M_Power = 1)')]:
    mask = oof_is_m == flag
    seg_mape = mean_absolute_percentage_error(oof_y_true[mask], oof_y_pred[mask])
    print(f"{nazwa}: n={mask.sum()} | MAPE = {seg_mape:.2%}")
