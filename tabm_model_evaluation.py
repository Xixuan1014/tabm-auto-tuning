def plot_auc(df1, cut_des=None, *, evaluation_role=None):
    """Plot ROC and a metrics table for data that already contains ``tabm_prob``.

    By default evaluate ``role=val`` first, falling back to ``role=test``. Return
    ``(fig, result_df)``, shared with the sync API and ``evaluate_model``.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import auc, roc_auc_score, roc_curve

    if cut_des is None:
        try:
            from .tabm_utils import cut_des as default_cut_des
        except ImportError:
            from tabm_utils import cut_des as default_cut_des
        cut_des = default_cut_des

    plt.rcParams['font.size'] = 11
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor='white')

    # run_pipeline produces train/test roles, while evaluate_model uses train/val;
    # prefer val by default, fall back to test, or use the explicitly requested role.
    available_roles = set(df1['role'].unique()) if 'role' in df1.columns else set()
    if evaluation_role is None:
        evaluation_role = 'val' if 'val' in available_roles else 'test'
    if evaluation_role not in available_roles:
        raise ValueError(
            f"No evaluation role {evaluation_role!r} in df1['role'],"
            f"available roles: {sorted(available_roles)}"
        )
    df_test = df1[df1['role'] == evaluation_role]
    fpr, tpr, thresholds = roc_curve(df_test['flagy'], df_test['tabm_prob'])
    roc_auc = auc(fpr, tpr)

    axes[0].fill_between(fpr, tpr, alpha=0.3, color='darkorange')
    axes[0].plot(fpr, tpr, color='#FF6B35', lw=3, label=f'AUC = {roc_auc:.4f}')
    axes[0].plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', alpha=0.7, label='Random')

    axes[0].set_xlim([-0.02, 1.02])
    axes[0].set_ylim([-0.02, 1.02])
    axes[0].set_xlabel('FPR', fontweight='bold')
    axes[0].set_ylabel('TPR', fontweight='bold')
    axes[0].set_title('ROC Curve', fontweight='bold', pad=15)
    axes[0].legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].set_facecolor('#FAFAFA')


    def sk_var_est(data, var, flag, cut=None):
        data['prob'] = data[var].copy()
        
        auc_ = []
        ks = []
        data_set = []
        
        datas = data[['prob', flag, cut]].copy()
        
        if cut is not None:
            for i in data[cut].unique():
                auc_.append(roc_auc_score(y_true=datas[datas[cut] == i][flag], y_score=datas[datas[cut] == i]['prob']))
                fpr, tpr, _ = roc_curve(y_true=datas[datas[cut] == i][flag], y_score=datas[datas[cut] == i]['prob'])
                ks.append(max(abs(tpr - fpr)))
                data_set.append(i)
        
        data_est = pd.DataFrame({"role": data_set, "auc": auc_, "ks": ks})
        
        q20 = data[var].quantile([i/100 for i in range(0, 100, 5)])
        q20 = sorted({float(value) for value in q20.values})
        if len(q20) < 2:  # near-constant scores cannot be binned; use one interval
            q20 = [-np.inf, np.inf]
        data['q20_score'] = pd.cut(data[var], bins=q20, include_lowest=True)
        
        q20_data = pd.DataFrame()
        for i in data[cut].unique():
            q20s = cut_des(data[data[cut] == i], 'q20_score', flag)   
            q20s['role'] = i
            q20s = q20s.iloc[[-1]]
            q20_data = pd.concat([q20_data, q20s])
        
        q20_data = q20_data[['role', 'lift']]
        
        result = data_est.merge(q20_data, on='role', how='left')
        
        return result


    result_df = sk_var_est(df1, 'tabm_prob', 'flagy', 'role')

    result_df = result_df[result_df['role'] == evaluation_role].drop('role', axis=1)

    axes[1].axis('off')

    cell_text = result_df.round(4).values
    col_labels = ['AUC', 'KS', 'Lift(Top5%)']   

    header_color = '#2E86AB'

    table = axes[1].table(
        cellText=cell_text,
        colLabels=col_labels,
        cellLoc='center',
        loc='center',
        colColours=[header_color] * len(col_labels),
        colWidths=[0.3, 0.3, 0.3]   
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)

    for i in range(len(col_labels)):
        table[(0, i)].set_text_props(color='white', fontweight='bold')
        table[(0, i)].set_height(0.08)

    for i in range(1, len(result_df) + 1):
        for j in range(len(col_labels)):
            table[(i, j)].set_height(0.06)
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#F5F5F5')

    table.scale(1.3, 2)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3)
    plt.show()
    return fig, result_df

def evaluate_model(df1, df, searcher, cut_des=None):
    """Return (scored df1, validation metrics table, figure) and show the figure.

    Keep the original df1 copy and prediction logic; df must already have tabm_prob, which is rounded in place.
    """
    import numpy as np
    from sklearn.model_selection import train_test_split

    ratio = searcher.test_ratio      # e.g. 0.3
    rs    = searcher.random_state    # 42
    flagy = searcher.target_col      # 'flagy'
    _, val_part = train_test_split(
        df1,
        test_size=ratio,
        random_state=rs,
        stratify=df1[flagy],
    )
    val_mask = df1.index.isin(val_part.index)

    df1 = df1.copy()
    df1['role'] = np.where(val_mask, 'val', 'train')
    df1['role'].value_counts()
    df1['tabm_prob'] = searcher.predict(df1)     # score the whole df1
    df1[['tabm_prob']].head()
    # df['tabm_prob'] = df['tabm_prob'] + 0.0012  # add 0.0012
    # df['tabm_prob'] = df['tabm_prob'].clip(0, 1)
    df['tabm_prob'] = df['tabm_prob'].round(4)

    fig, result_df = plot_auc(
        df1,
        cut_des=cut_des,
        evaluation_role="val",
    )
    return df1, result_df, fig
