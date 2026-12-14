"""Helper functions extracted from tabm_peizhi.py; calculation logic is unchanged."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def feature_importance(model):
    gain = pd.DataFrame({'feature': model.feature_name(
    ), 'gain': model.feature_importance(importance_type='gain')})
    split = pd.DataFrame({'feature': model.feature_name(
    ), 'split': model.feature_importance(importance_type='split')})
    out = gain.merge(split, how='left', on=['feature'], validate='1:1')
    return out

def cut_des(data,score,flagy):
    datas = data[[score,flagy]].copy()
    datas.columns = ['cut','bad']
    datas['counts'] = 1
    datasgr = datas.groupby('cut',observed=False).sum().reset_index()
    datasgr['bad_rate'] = datasgr['bad']/datasgr['counts']
    datasgr['cus_bad'] = datasgr['bad'].cumsum()
    datasgr['cus_counts'] = datasgr['counts'].cumsum()
    datasgr['cus_bad_rate'] = datasgr['cus_bad']/datasgr['cus_counts']
    datasgr['lift'] = datasgr['bad_rate']/(datasgr['bad'].sum()/datasgr['counts'].sum())
    datasgr['cus_lift'] = datasgr['cus_bad_rate']/(datasgr['bad'].sum()/datasgr['counts'].sum())
    
    return datasgr

def cal_auc(y_true: iter, y_score: iter) -> float:
    """
    Calculate AUC.
    If the result is below 0.5, use 1-res to keep it in a reasonable range.
    Return -1 on error, usually when y_true has only one class.
    """
    y_true, y_score = drop_na(y_true, y_score)
    try:
        auc =  round(roc_auc_score(y_true=y_true, y_score=y_score), 4)
        return max(auc, 1-auc)
    except ValueError:
        return -1.0

def cal_ks(y_true: iter, y_score: iter) -> float:
    """
    Calculate KS.
    If the result is below 0.5, use 1-res to keep it in a reasonable range.
    Return -1 on error, usually when y_true has only one class.
    """
    y_true, y_score = drop_na(y_true, y_score)
    try:
        fpr, tpr, _ = roc_curve(y_true=y_true, y_score=y_score)
        return round(max(abs(tpr - fpr)), 4)
    except ValueError:
        return -1.0

def group_auc_ks(df: pd.DataFrame, cut: str, y_name: str, score_name: str) -> pd.DataFrame:
    """
    Calculate AUC/KS for one score, grouped (e.g. by institution, month, train/test/oot).
    cut: grouping column
    y_name: label column
    score_name: score column
    """
    all_auc = cal_auc(y_true=df[y_name], y_score=df[score_name])
    all_ks = cal_ks(y_true=df[y_name], y_score=df[score_name])
    group_auc = df.groupby(cut).apply(lambda x: cal_auc(x[y_name], x[score_name]))
    group_ks = df.groupby(cut).apply(lambda x: cal_ks(x[y_name], x[score_name]))
    res_df = pd.DataFrame([group_auc, group_ks]).T
    # res_df = res_df.append(pd.DataFrame(res_df.mean(), columns=['MEAN']).T)
    # res_df = res_df.append()
    
    res_df = pd.concat([res_df, pd.DataFrame(res_df.mean(), columns=['MEAN']).T, pd.DataFrame([[all_auc, all_ks]], index=['ALL'])])
    res_df.columns=['auc', 'ks']
    return res_df

def drop_na(y_true: iter, y_score: iter) -> tuple:
    """
    Drop NA rows before calculating AUC/KS for one score.
    """
    tmp_df = pd.DataFrame(zip(y_true, y_score), columns='y_true y_score'.split()).dropna(how='any')
    return tmp_df['y_true'].to_list(), tmp_df['y_score'].to_list()

def batch_group_auc_ks(df: pd.DataFrame, cut: str, y_name: str, score_name_list: list) -> pd.DataFrame:
    """
    Calculate AUC/KS for a set of scores, grouped (e.g. by institution, month, train/test/oot).
    cut: grouping column
    y_name: label column
    score_name_list: list of score columns
    """
    res_dict = {}
    total = len(score_name_list)
    for i, score_name in enumerate(score_name_list):
        # print(f"{now()}\tcalculating\t{score_name}\t{i + 1}/{total}", end='\r')
        res_dict[score_name] = group_auc_ks(df, cut, y_name, score_name)
    return pd.concat(res_dict, axis=1)
