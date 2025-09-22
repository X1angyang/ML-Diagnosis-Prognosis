import shap
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, f1_score, matthews_corrcoef
from lifelines.statistics import logrank_test
from lifelines import CoxPHFitter


def shap_importance(model, X, type_='xgboost', background=None):
    if X.shape[0] >= 300:
        X = X.iloc[:300, :]
    if type_ in ['xgboost', 'GBM']:
        explainer = shap.Explainer(model)
        shap_values_raw = explainer(X)
        global_importance = np.abs(shap_values_raw.values).mean(axis=0)
    elif type_ in ['SVM', 'NaiveBayes', 'MLP']:
        explainer = shap.KernelExplainer(model.predict_proba, X)
        shap_values_raw = explainer(X)[:, :, 1]
        global_importance = np.abs(shap_values_raw.values).mean(axis=0)
    elif type_ in ['CoxPH']:
        explainer = shap.KernelExplainer(model.predict_partial_hazard, X)
        shap_values_raw = explainer(X)
        global_importance = np.abs(shap_values_raw.values).mean(axis=0)
    elif type_ in ['LDA', 'Ridge']:
        explainer = shap.LinearExplainer(model, X)
        # 3. 计算SHAP值
        shap_values_raw = explainer(X)
        print(shap_values_raw.shape)
        global_importance = np.abs(shap_values_raw.values).mean(axis=0)
    else:
        # RF
        explainer = shap.TreeExplainer(model)
        shap_values_raw = explainer(X)[:, :, 1]
        global_importance = np.abs(shap_values_raw.values).mean(axis=0)

    # 创建一个包含特征名和重要性得分的DataFrame
    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': global_importance
    })
    # 按重要性从高到低排序
    importance_df = importance_df.sort_values('importance', ascending=False)
    return importance_df, shap_values_raw


def get_metrics(labels, predict_prob):
    """
    简化版评估函数
    返回:
        sensitivity: 敏感性(召回率)
        specificity: 特异性
        f1: F1分数
    """
    preddict = [1 if pred >= 0.5 else 0 for pred in predict_prob]
    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(labels, preddict).ravel()

    metrics = {
        'MCC': matthews_corrcoef(labels, preddict),
        'accuracy': accuracy_score(labels, preddict),
        'auc': roc_auc_score(labels, predict_prob),
        'f1': f1_score(labels, preddict),
        'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
        'prob': list(predict_prob),
        'raw_label': list(labels),
        'predict_label': preddict
    }
    return metrics


def sigmoid(x):
    """将decision_function输出转换为概率的辅助函数"""
    return 1 / (1 + np.exp(-x))


def my_logrank_test(data):
    # 3. log-rank 检验
    df_high = data[data['risk_group'] == 'High risk']
    df_low = data[data['risk_group'] == 'Low risk']

    results = logrank_test(
        df_high['time'], df_low['time'],
        event_observed_A=df_high['status'], event_observed_B=df_low['status']
    )
    logrank_p = results.p_value
    return logrank_p


def cal_hr(data):
    cph_group = CoxPHFitter()
    df_for_cox = data[['time', 'status', 'risk_group']].copy()
    df_for_cox['risk_group'] = (df_for_cox['risk_group'] == 'High risk').astype(int)
    cph_group.fit(df_for_cox, duration_col='time', event_col='status')
    hr = np.exp(cph_group.params_['risk_group'])
    ci_lower = np.exp(cph_group.confidence_intervals_.loc['risk_group', '95% lower-bound'])
    ci_upper = np.exp(cph_group.confidence_intervals_.loc['risk_group', '95% upper-bound'])
    return hr, ci_lower, ci_upper