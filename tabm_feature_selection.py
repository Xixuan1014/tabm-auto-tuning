# -*- coding: utf-8 -*-
"""
tabm_feature_selection
==========================
Standalone revision based on tabm_feature_selection_1010 (original file unchanged).

Selection rules
--------
1. Forced features are always kept and excluded from LightGBM ranking.
2. If candidates <= total_target (default 500), no filtering is done and all are kept.
3. If candidates > total_target:
   - Keep all text / non-numeric features;
   - Rank only the remaining numeric features by LightGBM gain;
   - Numeric features to add = total_target - text features - forced features.
4. total_target is a strict upper bound. If "forced + text features" alone exceeds
   total_target, the rules cannot be satisfied, so ValueError is raised.

When forced features overlap text features, they are counted once: forced features
take priority, and only the remaining non-numeric features count as "text features".
"""

import logging

try:
    from log_config import logger_console as LOG
except ImportError:  # public release: fall back to standard logging if the internal module is unavailable
    LOG = logging.getLogger(__name__)


FEATS_ID = ['cus_num', 'id', 'cell', 'name', 'user_date', 'role', 'flagy']

def _deduplicate(values):
    """Deduplicate while preserving the original order."""
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def select_features(df, feature_importance=None,
                    forced_features=None, total_target=500):
    """Return the final feature list using the 500-feature rules.

    Parameters
    ----
    df : pandas.DataFrame
        Must contain role, flagy, and candidate features. LGB filtering requires
        role=train; validation prefers test, falling back to val.
    feature_importance : callable, optional
        Convert a trained LightGBM model into a DataFrame with at least feature
        and gain columns. Defaults to tabm_utils.feature_importance.
    forced_features : sequence[str], optional
        Features to keep unconditionally, excluded from LightGBM ranking.
    total_target : int, default 500
        Target feature count when filtering. Candidates at or below this value are all kept.

    Returns
    ----
    list[str]
        Order: forced features, text / non-numeric features, then numeric features selected by gain.
        With no filtering, forced features come first and the rest keep df.columns order.
    """
    import pandas as pd

    if isinstance(total_target, bool) or not isinstance(total_target, int):
        raise TypeError("total_target must be a positive integer")
    if total_target <= 0:
        raise ValueError("total_target must be a positive integer")

    if forced_features is None:
        forced_features = []
    elif isinstance(forced_features, str):
        forced_features = [forced_features]
    else:
        forced_features = list(forced_features)
    forced_features = _deduplicate(forced_features)

    missing = [feature for feature in forced_features
               if feature not in df.columns]
    if missing:
        raise ValueError(f"forced_features not in df.columns: {missing}")

    id_hit = [feature for feature in forced_features
              if feature in FEATS_ID]
    if id_hit:
        LOG.warning("forced_features hit ID/label columns and were ignored: %s", id_hit)
        forced_features = [feature for feature in forced_features
                           if feature not in FEATS_ID]

    forced_set = set(forced_features)

    # Regular candidates follow the original rules: drop ID columns, label columns, and $NM_ prefixed fields.
    # forced_features is a hard constraint and is kept even if it starts with $NM_.
    regular_features = [
        column for column in df.columns
        if column not in FEATS_ID
        and not column.startswith('other')      # drop columns starting with 'other'
        and not column.startswith('$NM_')
        and column not in forced_set
    ]
    all_features = forced_features + regular_features

    non_numeric_forced = [
        feature for feature in forced_features
        if not pd.api.types.is_numeric_dtype(df[feature])
    ]
    if non_numeric_forced:
        LOG.info("Forced features contain text/non-numeric fields; kept by hard constraint: %s",
                 non_numeric_forced)

    LOG.info(
        "candidates=%s, forced=%s, target=%s",
        len(all_features), len(forced_features), total_target,
    )

    # Exactly 500 also needs no filtering; only strictly above 500 enters the logic below.
    if len(all_features) <= total_target:
        LOG.info("candidates <= %s, no filtering, kept %s features",
                 total_target, len(all_features))
        return all_features

    text_features = [
        feature for feature in regular_features
        if not pd.api.types.is_numeric_dtype(df[feature])
    ]
    numeric_features = [
        feature for feature in regular_features
        if pd.api.types.is_numeric_dtype(df[feature])
    ]

    required_features = forced_features + text_features
    numeric_quota = total_target - len(required_features)

    LOG.info(
        "features > %s: forced=%s, text/non-numeric=%s, "
        "numeric candidates=%s, LGB numeric selected=%s",
        total_target, len(forced_features), len(text_features),
        len(numeric_features), max(0, numeric_quota),
    )

    # total_target is a strict upper bound. Forced and text features must all be kept,
    # so exceeding it makes the rules impossible; raise instead of returning too many.
    if numeric_quota < 0:
        raise ValueError(
            f"forced + text features total {len(required_features)}, "
            f"which exceeds the feature limit {total_target} and cannot all be kept"
        )
    if numeric_quota == 0:
        LOG.info("forced + text features exactly reach the limit; skipping LGB")
        return required_features

    if len(numeric_features) < numeric_quota:
        # Should not happen (candidates already exceed target); keep a defensive check
        # to avoid silently returning too few features on bad dtypes or column names.
        raise ValueError(
            f"Only {len(numeric_features)} numeric features available for selection, "
            f"fewer than the required {numeric_quota}"
        )

    # Import LightGBM and the default importance helper only when numeric filtering is needed,
    # so no model is trained when <=500 or hard-kept items already fill the target.
    import lightgbm as lgb

    if feature_importance is None:
        if __package__:
            from .tabm_utils import feature_importance as default_helper
        else:
            from tabm_utils import feature_importance as default_helper
        feature_importance = default_helper

    required_columns = {'role', 'flagy'}
    missing_required = sorted(required_columns.difference(df.columns))
    if missing_required:
        raise ValueError(f"LGB filtering required but df is missing: {missing_required}")

    train_df = df[df['role'] == 'train']
    if train_df.empty:
        raise ValueError("LightGBM training set is empty: no train rows in role")

    if (df['role'] == 'test').any():
        test_df = df[df['role'] == 'test']
        LOG.info("LightGBM validation set uses role=test")
    else:
        test_df = df[df['role'] == 'val']
        LOG.info("LightGBM validation set uses role=val")

    LOG.info("df shape: %s", df.shape)
    LOG.info("LGB numeric candidates: %s", len(numeric_features))
    LOG.info("train_df shape: %s", train_df.shape)
    LOG.info("validation_df shape: %s", test_df.shape)
    LOG.info(
        "train label distribution: %s",
        train_df['flagy'].value_counts(dropna=False).to_dict(),
    )
    if not test_df.empty:
        LOG.info(
            "validation label distribution: %s",
            test_df['flagy'].value_counts(dropna=False).to_dict(),
        )

    lgb_train = lgb.Dataset(
        train_df[numeric_features],
        label=train_df['flagy'],
        feature_name=list(numeric_features),
        free_raw_data=False,
        params={'max_bin': 24},
    )

    lgb_test = None
    if test_df.empty:
        LOG.warning("No role=test/val validation samples; LightGBM evaluates on training set only")
    else:
        lgb_test = lgb.Dataset(
            test_df[numeric_features],
            label=test_df['flagy'],
            feature_name=list(numeric_features),
            free_raw_data=False,
            params={'max_bin': 24},
            reference=lgb_train,
        )

    params = {
        'seed': 71,
        'bagging_seed': 71,
        'feature_fraction_seed': 71,
        'data_random_seed': 71,
        'deterministic': True,
        'force_col_wise': True,
        'n_jobs': 1,
        'metric': 'auc',
        'objective': 'binary',
        'verbose': -1,
        'bagging_freq': 5,
        'boosting_type': 'gbdt',
        'feature_fraction': 0.6507,
        'learning_rate': 0.016309258532331553,
        'max_bin': 24,
        'max_depth': 2,
        'min_child_weight': 31.439700160659317,
        'min_data_in_leaf': 164,
        'num_leaves': 16,
        'reg_alpha': 7.7152,
        'reg_lambda': 3.1121,
        'bagging_fraction': 0.3527,
    }

    results = {}
    valid_sets = [lgb_train]
    valid_names = ['train']
    if lgb_test is not None:
        valid_sets.append(lgb_test)
        valid_names.append('test')

    model = lgb.train(
        params,
        lgb_train,
        num_boost_round=260,
        valid_sets=valid_sets,
        valid_names=valid_names,
        callbacks=[
            lgb.record_evaluation(results),
            lgb.log_evaluation(300),
        ],
    )

    importance = feature_importance(model)
    importance_columns = {'feature', 'gain'}
    missing_importance_columns = sorted(
        importance_columns.difference(importance.columns)
    )
    if missing_importance_columns:
        raise ValueError(
            "feature_importance result is missing columns: "
            f"{missing_importance_columns}"
        )

    numeric_set = set(numeric_features)
    ranked_features = _deduplicate(
        importance.sort_values(
            by='gain', ascending=False, kind='mergesort'
        )['feature'].tolist()
    )
    selected_numeric = [
        feature for feature in ranked_features if feature in numeric_set
    ][:numeric_quota]

    # Some custom feature_importance helpers omit zero-importance fields; fill them
    # in original column order so the final count is exactly total_target.
    if len(selected_numeric) < numeric_quota:
        selected_set = set(selected_numeric)
        omitted_numeric = [
            feature for feature in numeric_features
            if feature not in selected_set
        ]
        missing_count = numeric_quota - len(selected_numeric)
        LOG.warning(
            "Importance result provided only %s valid numeric features; filling %s in original order",
            len(selected_numeric), missing_count,
        )
        selected_numeric.extend(omitted_numeric[:missing_count])

    features = required_features + selected_numeric
    if len(features) != total_target:
        raise RuntimeError(
            f"Unexpected feature count: expected {total_target}, got {len(features)}"
        )

    LOG.info(
        "tabm_feats: n=%s forced=%s text=%s numeric_selected=%s feats=%s",
        len(features), len(forced_features), len(text_features),
        len(selected_numeric), features,
    )
    return features


if __name__ == '__main__':
    # Example:
    # feats = select_features(
    #     df,
    #     forced_features=['feat_a', 'feat_b'],
    #     total_target=500,
    # )
    # print(len(feats))
    pass
