import itertools
from typing import List, Tuple, Dict, Any

import pandas as pd
import numpy as np
from scipy.stats import beta

def get_bin_col(
        df,
        col, 
        is_category = False,
        n_bins = 10,
        min_frequency = 100, 
        bin_col_name = 'bin_col'
):
    df = df.copy()
    if is_category:
        X = df[col].value_counts(dropna = False)
        if isinstance(min_frequency, float) and 0<= min_frequency <= 1:
            min_frequency = min_frequency * len(df)

        infrequent_categories = X[X < min_frequency].index.tolist()
        bin_col = df[col].replace(infrequent_categories, 'other')
        df[bin_col_name] = bin_col
        return df, bin_col_name
    else:
        if df[col].nunique() > n_bins:
            quantiles = np.linspace(0, 100, n_bins)
            bin_edges = np.asarray(np.nanpercentile(df[col], quantiles, method = 'lower'))
            bin_edges[-1] = np.inf
            bin_edges = np.sort(np.unique(bin_edges))
            bin_edges[0] = -np.inf
            bin_col = pd.cut(df[col], bin_edges)
        else:
            bin_col = df[col].astype('category')

        bin_col = bin_col.cat.add_categories(['missing'])

        bin_col = bin_col.fillna('missing')
        df[bin_col_name] = bin_col
        return df, bin_col_name 
    
def calc_woe_by_bins(
        df: pd.DataFrame,
        bin_col_name: str,
        target,
        agg_date_col,
        ci: bool = True, 

):
    
    def _woe(
            positive_events,
            total_positive_events,
            negative_events,
            total_negative_events,
            epsilon = 0.01
    ):
        positive_events = np.where(positive_events == 0, epsilon, positive_events)
        total_positive_events = np.where(total_positive_events == 0, epsilon, total_positive_events)
        negative_events = np.where(negative_events == 0, epsilon, negative_events)
        total_negative_events = np.where(total_negative_events == 0, epsilon, total_negative_events)
        woe = np.log(positive_events / (total_positive_events)) - np.log((negative_events / (total_negative_events)))
        woe = np.where(np.isinf(woe), np.sign(woe) * 10, woe) 
        woe = np.where(np.isnan(woe), 0, woe)
        return woe
    
    def _clopper_pearson(k, n, alpha = 0.05):
        p_u = beta.ppf(1 - alpha / 2, k, n - k + 1)
        p_o = beta.ppf(alpha / 2, k + 1, n - k)
        return p_u, p_o
    
    total_events = pd.crosstab(df[agg_date_col], df[target], dropna = True).rename({0: 'total_neg_events', 1: 'total_pos_events'}, axis = 1)
    binned_events = pd.crosstab([df[agg_date_col], df[bin_col_name]], df[target], dropna = True).rename({0: 'neg_events', 1: 'pos_events'}, axis = 1)  

    df_woe = binned_events.reset_index().merge(total_events, on = agg_date_col)
    df_woe['woe'] = _woe(
        df_woe['pos_events'],
        df_woe['total_pos_events'],
        df_woe['neg_events'],
        df_woe['total_neg_events']
    )

    df_woe['lb_event_rate'], df_woe['ub_event_rate'] = _clopper_pearson(df_woe['pos_events'], df_woe['pos_events'] + df_woe['neg_events'])
    df_woe['lb_pos_events'], df_woe['ub_pos_events'] = df_woe['lb_event_rate'] * (df_woe['pos_events'] + df_woe['neg_events']), df_woe['ub_event_rate'] * (df_woe['pos_events'] + df_woe['neg_events'])
    df_woe['lb_neg_events'], df_woe['ub_neg_events'] = (1 - df_woe['lb_event_rate']) * (df_woe['total_pos_events'] + df_woe['total_neg_events']), (1 - df_woe['ub_event_rate']) * (df_woe['total_pos_events'] + df_woe['total_neg_events'])

    df_woe["lb_woe"] = _woe(
        df_woe['lb_pos_events'],
        df_woe['total_pos_events'],
        df_woe['lb_neg_events'],
        df_woe['total_neg_events']
    )

    df_woe["ub_woe"] = _woe(
        df_woe['ub_pos_events'],
        df_woe['total_pos_events'],
        df_woe['ub_neg_events'],
        df_woe['total_neg_events']
    )

    return df_woe[[agg_date_col, bin_col_name, 'lb_woe', 'woe', 'ub_woe']]