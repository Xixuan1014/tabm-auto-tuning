def train_and_inference(df1, feats, batch_group_auc_ks=None):
    """Run the tabm_auto_v5 pipeline on cuda:0: search, train, save, and report metrics."""
    if __package__:
        from .tabm_auto_v5 import run_pipeline
    else:
        from tabm_auto_v5 import run_pipeline
    if __package__:
        from .tabm_utils import batch_group_auc_ks as default_helper
    else:
        from tabm_utils import batch_group_auc_ks as default_helper
    if batch_group_auc_ks is None:
        batch_group_auc_ks = default_helper

    searcher, scored_df, metrics = run_pipeline(
        df1,                           
        feature_cols=feats,
        eval_fn=batch_group_auc_ks, 
        device='cuda:0',               
    )
    return searcher, scored_df, metrics


def predict_model(df, model):
    """Predict with a trained searcher or a model returned by load_tabm; return probabilities."""
    return model.predict(df)
