import os
import random

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor, early_stopping
from sklearn.model_selection import KFold

SEED = 42

# Последние дни обучающей части под раннюю остановку
ES_DAYS = 7

LGBM_PARAMS = dict(
    n_estimators=1000,
    learning_rate=0.02,
    num_leaves=95,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=SEED,
    verbose=-1,
)

NUMERIC_FEATURES = [
    'n_stores',
    'avg_temperature',
    'avg_humidity',
    'precpt',
    'avg_wind_level',
    'holiday_flag',
    'activity_flag',
    'week',
    'day',
    'is_weekend',
    'is_product_60',
    'is_product_452',
    'prod_p05_med',
    'prod_p95_med',
    'prod_width_med',
]

CATEGORICAL_FEATURES = [
    'management_group_id',
    'first_category_id',
    'second_category_id',
    'third_category_id',
    'product_id',
    'dow',
    'month',
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


# Признаки
def build_features(df):
    df = df.copy()
    # Календарные признаки
    df['dow'] = df['dt'].dt.dayofweek
    df['month'] = df['dt'].dt.month
    df['week'] = df['dt'].dt.isocalendar().week.astype(int)
    df['day'] = df['dt'].dt.day
    df['is_weekend'] = (df['dow'] >= 5).astype(int)

    # Флаги для товаров 60 и 452, которые были выделены в EDA
    df['is_product_60'] = (df['product_id'] == 60).astype(int)
    df['is_product_452'] = (df['product_id'] == 452).astype(int)
    return df



# Признаки по товару (медианы цены)
def median_tables(src):
    s = src.copy()
    s['width'] = s['price_p95'] - s['price_p05']

    prod = s.groupby('product_id')[['price_p05', 'price_p95', 'width']].median()
    prod.columns = ['prod_p05_med', 'prod_p95_med', 'prod_width_med']

    cat = s.groupby('third_category_id')[['price_p05', 'price_p95', 'width']].median()
    cat.columns = ['cat_p05_med', 'cat_p95_med', 'cat_width_med']

    glob = {
        'prod_p05_med': s['price_p05'].median(),
        'prod_p95_med': s['price_p95'].median(),
        'prod_width_med': s['width'].median(),
    }
    return prod.reset_index(), cat.reset_index(), glob

# Добавляем медианы в таблицу
# Сначала пытаемся взять медиану по товару, 
# если товара в трейне не было, то по категории
# если и там нет - глобальная медиана
def apply_medians(df, prod, cat, glob):
    out = df.merge(prod, on='product_id', how='left')
    out = out.merge(cat, on='third_category_id', how='left')
    for base in ['p05', 'p95', 'width']:
        pcol, ccol = f'prod_{base}_med', f'cat_{base}_med'
        out[pcol] = out[pcol].fillna(out[ccol]).fillna(glob[pcol])
    return out[['prod_p05_med', 'prod_p95_med', 'prod_width_med']].reset_index(drop=True)


def add_oof_medians(src, n_splits=5):
    src = src.reset_index(drop=True)
    res = pd.DataFrame(
        index=src.index,
        columns=['prod_p05_med', 'prod_p95_med', 'prod_width_med'],
        dtype=float,
    )
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr_idx, va_idx in kf.split(src):
        prod, cat, glob = median_tables(src.iloc[tr_idx])
        res.iloc[va_idx] = apply_medians(src.iloc[va_idx], prod, cat, glob).values
    out = src.copy()
    out[['prod_p05_med', 'prod_p95_med', 'prod_width_med']] = res
    return out


def build_matrix(fit_src, eval_df):
    prod, cat, glob = median_tables(fit_src)
    fit = add_oof_medians(fit_src)
    evalu = eval_df.copy().reset_index(drop=True)
    evalu[['prod_p05_med', 'prod_p95_med', 'prod_width_med']] = apply_medians(evalu, prod, cat, glob).values
    return fit, evalu


# Обучение
def train_models(X_fit, X_eval):

    cutoff = X_fit['dt'].max() - pd.Timedelta(days=ES_DAYS)
    tr = X_fit[X_fit['dt'] < cutoff]
    es = X_fit[X_fit['dt'] >= cutoff]

    preds = {}
    for col, alpha in [('price_p05', 0.05), ('price_p95', 0.95)]:
        model = LGBMRegressor(objective='quantile', alpha=alpha, **LGBM_PARAMS)
        model.fit(
            tr[FEATURES], tr[col],
            categorical_feature=CATEGORICAL_FEATURES,
            eval_set=[(es[FEATURES], es[col])],
            eval_metric='quantile',
            callbacks=[early_stopping(stopping_rounds=50, verbose=False)],
        )
        preds[col] = model.predict(X_eval[FEATURES])
    return preds['price_p05'], preds['price_p95']


def raw_bounds(p05, p95):
    """Защита от пересечения границ и отрицательных значений."""
    lo = np.minimum(p05, p95)
    hi = np.maximum(p05, p95)
    return np.maximum(0.0, lo), np.maximum(0.0001, hi)


# Метрика
def pinball_loss(y_true, y_pred, alpha):
    d = y_true - y_pred
    return np.mean(np.maximum(alpha * d, (alpha - 1) * d))


# Сохранение
def save_predictions(test, out_p05, out_p95, path='results/predictions.csv'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    predictions = pd.DataFrame({
        'row_id': test['row_id'],
        'price_p05': out_p05,
        'price_p95': out_p95,
    })
    predictions.to_csv(path, index=False)
    print(f'Предсказания сохранены: {path}')
    return path


# Пайплайн
def predict_test(train, test):
    """Финальный прогноз"""
    X_fit, X_test = build_matrix(train, test)
    p05, p95 = train_models(X_fit, X_test)
    out_p05, out_p95 = raw_bounds(p05, p95)
    save_predictions(test, out_p05, out_p95)


def main():
    np.random.seed(SEED)
    random.seed(SEED)

    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')
    train['dt'] = pd.to_datetime(train['dt'])
    test['dt'] = pd.to_datetime(test['dt'])

    train = build_features(train)
    test = build_features(test)

    predict_test(train, test)


if __name__ == '__main__':
    main()
