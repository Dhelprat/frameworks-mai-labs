from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, f1_score, make_scorer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def load_task(task):
    if task == 'classification':
        frame = pd.read_csv(ROOT / 'data/pop_failures.dat', sep=r'\s+')
        X = frame.drop(columns=['Study', 'Run', 'outcome'])
        y = (frame['outcome'] == 0).astype(int).rename('failure')
        train, test = train_test_split(np.arange(len(frame)), test_size=0.2,
                                       random_state=SEED, stratify=y)
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv = list(folds.split(X.iloc[train], y.iloc[train]))
    elif task == 'regression':
        frame = pd.read_csv(ROOT / 'data/delaney_solubility_with_descriptors.csv')
        X = frame.drop(columns='logS').round(10)
        y = frame['logS']
        groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
        train, test = next(splitter.split(X, y, groups))
        folds = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        cv = list(folds.split(X.iloc[train], y.iloc[train], groups[train]))
    else:
        raise ValueError('Unknown task')
    return {'task': task, 'X_train': X.iloc[train], 'X_test': X.iloc[test],
            'y_train': y.iloc[train], 'y_test': y.iloc[test], 'cv': cv}


def make_pipeline(model, scale=False, degree=1):
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('polynomial', PolynomialFeatures(degree=degree, include_bias=False)),
        ('scale', StandardScaler() if scale else 'passthrough'),
        ('model', model)])


def scoring(task):
    if task == 'classification':
        return {'F1_macro': make_scorer(f1_score, average='macro', zero_division=0),
                'F1_failure': make_scorer(f1_score, zero_division=0),
                'Balanced_accuracy': 'balanced_accuracy', 'Accuracy': 'accuracy',
                'Recall_failure': make_scorer(recall_score, zero_division=0),
                'ROC_AUC': 'roc_auc', 'Average_precision': 'average_precision'}
    return {'RMSE': 'neg_root_mean_squared_error',
            'MAE': 'neg_mean_absolute_error', 'R2': 'r2'}


def cv_result(model, data):
    result = cross_validate(model, data['X_train'], data['y_train'],
                            cv=data['cv'], scoring=scoring(data['task']),
                            error_score='raise', n_jobs=1)
    summary = {}
    for metric in scoring(data['task']):
        values = result['test_' + metric]
        if metric in ['RMSE', 'MAE']:
            values = -values
        summary['CV_' + metric] = values.mean()
        summary['SD_' + metric] = values.std(ddof=1)
    return summary


def metrics(model, X, y, task):
    prediction = model.predict(X)
    if task == 'classification':
        probability = model.predict_proba(X)[:, 1]
        return {'F1_macro': f1_score(y, prediction, average='macro', zero_division=0),
                'F1_failure': f1_score(y, prediction, zero_division=0),
                'Balanced_accuracy': balanced_accuracy_score(y, prediction),
                'Accuracy': accuracy_score(y, prediction),
                'Recall_failure': recall_score(y, prediction, zero_division=0),
                'ROC_AUC': roc_auc_score(y, probability),
                'Average_precision': average_precision_score(y, probability)}
    return {'RMSE': np.sqrt(mean_squared_error(y, prediction)),
            'MAE': mean_absolute_error(y, prediction), 'R2': r2_score(y, prediction)}


def evaluate_models(models, data, lab):
    rows = []
    fitted = {}
    predictions = []
    for name, template in models.items():
        row = {'Lab': lab, 'Task': data['task'], 'Variant': name}
        row.update(cv_result(template, data))
        model = clone(template)
        start = perf_counter()
        model.fit(data['X_train'], data['y_train'])
        row['Fit_seconds'] = perf_counter() - start
        row.update(metrics(model, data['X_test'], data['y_test'], data['task']))
        rows.append(row)
        fitted[name] = model
        if data['task'] == 'classification':
            table = pd.DataFrame({'Source_row': data['X_test'].index,
                                  'Actual': data['y_test'].to_numpy(),
                                  'Prediction': model.predict(data['X_test']),
                                  'Variant': name})
            table['Probability_failure'] = model.predict_proba(data['X_test'])[:, 1]
            predictions.append(table)
    result = pd.DataFrame(rows)
    path = ROOT / 'results'
    path.mkdir(exist_ok=True)
    result.to_csv(path / f'lab{lab}_{data["task"]}.csv', index=False)
    if predictions:
        pd.concat(predictions).to_csv(path / f'lab{lab}_classification_predictions.csv', index=False)
    return result, fitted


def search_table(search):
    table = pd.DataFrame(search.cv_results_)
    columns = ['params', 'mean_test_score', 'std_test_score', 'rank_test_score']
    columns += [c for c in table if c.startswith('split') and c.endswith('_test_score')]
    return table[columns].sort_values('rank_test_score').reset_index(drop=True)


def residual_summary(models, data):
    actual = data['y_test'].to_numpy()
    boundary = np.median(actual)
    groups = [('logS ≤ медианы', actual <= boundary),
              ('logS > медианы', actual > boundary)]
    rows = []
    for name in ['sklearn_improved', 'own_improved']:
        residuals = models[name].predict(data['X_test']) - actual
        for group, mask in groups:
            if not mask.any():
                continue
            mean_error = residuals[mask].mean()
            direction = 'завышение' if mean_error > 0 else ('занижение' if mean_error < 0 else 'нет')
            rows.append({'Модель': name, 'Группа': group, 'Объектов': int(mask.sum()),
                         'Средний остаток': mean_error,
                         'MAE': np.abs(residuals[mask]).mean(), 'Смещение': direction})
    return pd.DataFrame(rows)


