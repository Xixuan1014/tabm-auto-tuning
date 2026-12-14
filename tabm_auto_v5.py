# -*- coding: utf-8 -*-
"""
TabM automated hyperparameter search + model training wrapper
================================

Typical usage
--------
from tabm_auto_v5 import run_pipeline

# df1 is the modeling sample assigned by the platform; internally split 70% train / 30% validation by default.
#   eval_fn is your batch evaluation function, signature (df, role_col, target_col, prob_cols)
searcher, scored_df, metrics = run_pipeline(
    df1,                          # raw dataset (binary label flagy, no role column needed)
    feature_cols=tt_model.feature_name(),
    eval_fn=batch_group_auc_ks,   # calls batch_group_auc_ks(df,'role','flagy',['tabm_prob'])
    device='cuda:7',              # optional; auto-selects CUDA if omitted
)
# gap_limit=0.05 / n_trials=60 / timeout=7200 are fixed; no need to pass them

# Equivalent step-by-step usage:
#   from tabm_auto_v5 import TabMAuto
#   s = TabMAuto(df1, feature_cols, test_ratio=0.3, device='cuda:7')
#   s.search(); s.refit_final()
#   scored = s.score_df()                       # df1 + role + tabm_prob
#   metrics = batch_group_auc_ks(scored, 'role', 'flagy', ['tabm_prob'])
#
# Score df2 for validation:
#   df2['tabm_prob'] = s.predict(df2)
#   print(compute_ks(df2['flagy'].values, df2['tabm_prob'].values))
"""
"""
09/20/2026 changes
# Added a search seed so results are reproducible for the same sample, features, and labels
# Reworked best-parameter penalty: pruned trials are kept for selection; underfitting gets a higher penalty

10/22/2026 V4 changes
Changed training and scoring to apply sigmoid before taking the mean; see _predict_proba and predict

11/25/2026 V5 changes
# run_pipeline now takes the modeling sample assigned by the platform; interactive input removed.
# Default: stratified split into 70% train / 30% internal validation, controlled by test_ratio.
# When the client selects 90% for modeling, pass only that 90%; the remaining 10% is scored and reported after training.
# The automatic split uses role_col so splitting and internal evaluation groups stay consistent.
# Keeps V4 categorical support: numeric columns to float32, missing values to 0, StandardScaler then piecewise linear embeddings.
# Categorical columns map to int64 indices via the training vocabulary, then one-hot per column. Missing and unknown share index 0.
# String, object, category, and bool columns are detected automatically; integer categories need categorical_cols.
# The model saves category vocabularies; scoring after loading uses the training-time mapping.
# Config stores categorical column names and vocabularies; D_IN is raw feature count, D_FLATTEN is encoded input width.
"""



import gc
import os
import pickle
import random
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from scipy.stats import ks_2samp
import optuna

# Reduce CUDA memory fragmentation (PyTorch OOM guidance); must be set before CUDA initialization
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

# rtdl piecewise linear embedding (used in the TabM paper)
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
import tabm


# ─────────────────────────────────────────────────────────────
# General helpers
# ─────────────────────────────────────────────────────────────
def compute_ks(y_true, y_score):
    """Standard credit-scoring KS: maximum separation between positive and negative score distributions"""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    ks, _ = ks_2samp(pos, neg)
    return ks


def split(df, test_ratio, target_col='flagy', random_state=42,
          train_role='train', val_role='test', role_col='role'):
    """
    Split df by test_ratio: test_ratio=0 means all train; otherwise stratify out val.
    Return df with a role column (role in {train_role, val_role}).
    """
    from sklearn.model_selection import train_test_split
    df = df.reset_index(drop=True).copy()
    if test_ratio == 0 or test_ratio is None:
        df[role_col] = train_role
        return df
    df_train, df_test = train_test_split(
        df, test_size=test_ratio, random_state=random_state,
        stratify=df[target_col],
    )
    df_train[role_col] = train_role
    df_test[role_col] = val_role
    return pd.concat([df_train, df_test], ignore_index=True)


def make_loader(X, y, batch_size, shuffle=False):
    ds = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32).unsqueeze(1),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def numeric_features(df, columns):
    values = df[columns].to_numpy(dtype=np.float32, na_value=np.nan)
    return np.nan_to_num(values, nan=0)


def categorical_features(df, vocabularies):
    codes = np.zeros((len(df), len(vocabularies)), dtype=np.int64)
    for index, (column, vocabulary) in enumerate(vocabularies.items()):
        codes[:, index] = df[column].astype(object).map(vocabulary).fillna(0)
    return codes


def feature_loader(X_num, X_cat, y, batch_size, shuffle=False):
    features, labels = make_loader(X_num, y, batch_size).dataset.tensors
    dataset = TensorDataset(features, torch.from_numpy(X_cat), labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


class PiecewiseEmbedFlat(nn.Module):
    """Flatten piecewise linear embeddings: [B, n_num_features] -> [B, n_num_features*D_EMBED]"""
    def __init__(self, bins, d_embedding, cat_cardinalities=()):
        super().__init__()
        self.cat_cardinalities = tuple(cat_cardinalities)
        self.emb = PiecewiseLinearEmbeddings(
            bins=bins,
            d_embedding=d_embedding,
            activation=True,
            version='B',
        ) if bins else None

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            return self.emb(x).flatten(1)

        x_num, x_cat = x
        parts = [self.emb(x_num).flatten(1)] if self.emb is not None else []
        # Match TabM's categorical input convention: int64 IDs and one-hot per column.
        parts.extend(
            nn.functional.one_hot(x_cat[:, index], num_classes=size).to(x_num.dtype)
            for index, size in enumerate(self.cat_cardinalities)
        )
        return torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]


# ─────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────
class TabMAuto:
    """
    TabM automated hyperparameter search + trainer.

    Parameters
    ----
    df_train     : pd.DataFrame, raw dataset (binary label flagy).
                    With test_ratio, split train/val internally and add a role column to df.
    feature_cols : list of feature column names
    categorical_cols : list of categorical columns. None auto-detects string, object, category, and bool;
                       integer-encoded categories must be listed explicitly. [] treats all as numeric.
    target_col   : label column name (default 'flagy')
    test_ratio   : validation fraction (e.g. 0.3). 0 = all train (a small val is still carved out for gap control)
    role_col     : role column name (default 'role', matches batch_group_auc_ks)
    train_role   : role value for training rows (default 'train')
    val_role     : role value for validation rows (default 'val')
    device       : torch device; None auto-selects CUDA (e.g. 'cuda:7')
    gap_limit    : fixed 0.05 - overfitting threshold for train_ks - val_ks (5 points)
    batch_size   : fixed 4096
    max_epochs   : max 40 epochs per trial
    patience     : early stop after 6 epochs with no val_ks improvement
    gap_patience : early stop after 5 epochs with excessive gap
    n_trials     : fixed 60 - Optuna tries 60 hyperparameter combinations
    timeout      : fixed 7200 seconds (2 hours, then stop)
    fallback_val_size : when val is empty (e.g. test_ratio=0), carve 0.2 from train as val
    random_state : fixed 42
    """
    # Fixed parameters (hard-coded; no need to pass at call time)
    GAP_LIMIT   = 0.05
    N_TRIALS    = 60
    TIMEOUT      = 7200
    BATCH_SIZE   = 4096
    MAX_EPOCHS   = 40
    PATIENCE     = 6
    GAP_PATIENCE = 5
    FALLBACK_VAL = 0.2
    RANDOM_STATE = 42

    def __init__(self,
                 df_train,
                 feature_cols,
                 target_col='flagy',
                 test_ratio=None,
                 role_col='role',
                 train_role='train',
                 val_role='test',
                 device=None,
                 gap_limit=GAP_LIMIT,
                 batch_size=BATCH_SIZE,
                 max_epochs=MAX_EPOCHS,
                 patience=PATIENCE,
                 gap_patience=GAP_PATIENCE,
                 n_trials=N_TRIALS,
                 timeout=TIMEOUT,
                 fallback_val_size=FALLBACK_VAL,
                 random_state=RANDOM_STATE,
                 categorical_cols=None):
        self.feature_cols = list(feature_cols)
        if categorical_cols is None:
            categorical_cols = df_train[self.feature_cols].select_dtypes(
                include=['object', 'string', 'category', 'bool']
            ).columns
        self.categorical_cols = list(categorical_cols)
        if len(set(self.categorical_cols)) != len(self.categorical_cols):
            raise ValueError("duplicate columns in categorical_cols")
        unknown = set(self.categorical_cols).difference(self.feature_cols)
        if unknown:
            raise ValueError(f"categorical_cols must be a subset of feature_cols: {sorted(unknown)}")
        self.numeric_cols = [col for col in self.feature_cols if col not in self.categorical_cols]
        if not self.feature_cols:
            raise ValueError("feature_cols must contain at least one column")
        self.target_col = target_col
        self.test_ratio = test_ratio
        self.role_col = role_col
        self.train_role = train_role
        self.val_role = val_role
        self.gap_limit = gap_limit
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.gap_patience = gap_patience
        self.n_trials = n_trials
        self.timeout = timeout
        self.fallback_val_size = fallback_val_size
        self.random_state = random_state

        self.device = torch.device(device) if device else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        # Reproducibility: deterministic cuDNN, benchmark off
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        self.D_IN = len(self.feature_cols)
        self.D_OUT = 1

        # Data preparation
        self._prepare_data(df_train)

        # Result archive
        self.study = None
        self.best_params = None
        self.best_val_ks = 0.0
        self.best_gap = 999.0
        self.best_train_ks = 0.0
        self.best_epoch = 0
        self.best_trial_no = None

        # Final model
        self.model = None
        self.k = None

    # ----------------------------------------------------
    # Data prep: split train/val by role, scale, build loaders
    # ----------------------------------------------------
    def _prepare_data(self, df):
        df = df.reset_index(drop=True).copy()

        # test_ratio passed: split internally (works even without a role column in df)
        if self.test_ratio is not None:
            df = split(
                df, self.test_ratio,
                target_col=self.target_col,
                random_state=self.random_state,
                train_role=self.train_role,
                val_role=self.val_role,
                role_col=self.role_col,
            )
        else:
            if self.role_col not in df.columns:
                raise ValueError(
                    f"test_ratio=None but df has no '{self.role_col}' column; "
                    f"pass test_ratio or call split(df, ratio) first")

        # Keep a role-bearing df for score_df / evaluation
        self.df_split = df.copy()

        X_all = numeric_features(df, self.numeric_cols)
        y_all = df[self.target_col].values.astype(np.float32)

        train_idx = df.index[df[self.role_col] == self.train_role].values
        val_idx = df.index[df[self.role_col] == self.val_role].values

        # Fallback: no val (e.g. all train with test_ratio=0) -> split from train
        if len(val_idx) == 0 and len(train_idx) > 0:
            from sklearn.model_selection import train_test_split
            train_idx, val_idx = train_test_split(
                train_idx,
                test_size=self.fallback_val_size,
                random_state=self.random_state,
                stratify=y_all[train_idx].astype(int),
            )
            print(f"Warning: val is empty (test_ratio={self.test_ratio}), "
                  f"carved {self.fallback_val_size} from train as val for gap control")

        if len(train_idx) == 0:
            raise ValueError("no role=train samples, cannot train")

        # Fit scaler on train only
        scaler = StandardScaler().fit(X_all[train_idx]) if self.numeric_cols else None
        X_train_scaled = X_all[train_idx]
        X_val_scaled = X_all[val_idx]
        if scaler is not None:
            X_train_scaled = scaler.transform(X_train_scaled)
            X_val_scaled = scaler.transform(X_val_scaled)

        # Vocabulary uses training rows only; missing and unknown share code 0.
        self.cat_vocabularies = {
            col: {value: index for index, value in enumerate(df[col].iloc[train_idx].dropna().unique(), 1)}
            for col in self.categorical_cols
        }
        self.cat_cardinalities = [len(vocabulary) + 1 for vocabulary in self.cat_vocabularies.values()]
        X_train_cat = categorical_features(df.iloc[train_idx], self.cat_vocabularies)
        X_val_cat = categorical_features(df.iloc[val_idx], self.cat_vocabularies)

        y_train = y_all[train_idx]
        y_val = y_all[val_idx]

        self.scaler = scaler
        self.train_idx = train_idx
        self.val_idx = val_idx
        self.X_train_scaled = X_train_scaled
        self.X_val_scaled = X_val_scaled
        self.y_train = y_train
        self.y_val = y_val

        self.train_loader = feature_loader(
            X_train_scaled, X_train_cat, y_train, self.batch_size, shuffle=True
        )
        self.train_loader_eval = feature_loader(
            X_train_scaled, X_train_cat, y_train, self.batch_size
        )
        self.val_loader = feature_loader(X_val_scaled, X_val_cat, y_val, self.batch_size)

        print(f"device          : {self.device}")
        print(f"features        : {self.D_IN}")
        print(f"numeric features: {len(self.numeric_cols)}")
        print(f"categorical     : {len(self.categorical_cols)}")
        print(f"test_ratio      : {self.test_ratio}")
        print(f"train           : {len(train_idx):,}  bad rate {y_train.mean():.4f}")
        print(f"val             : {len(val_idx):,}  bad rate {y_val.mean():.4f}")
        print(f"train batches   : {len(self.train_loader)}")
        print(f"val   batches   : {len(self.val_loader)}")

    # ----------------------------------------------------
    # Bin edges (computed from scaled train data so refit/predict stay consistent)
    # ----------------------------------------------------
    def _make_bins(self, n_bins):
        if not self.numeric_cols:
            return []
        raw_edges = torch.quantile(
            torch.tensor(self.X_train_scaled, dtype=torch.float32),
            q=torch.linspace(0, 1, n_bins + 1),
            dim=0,
        )
        bins_list = []
        for i in range(raw_edges.shape[1]):
            edges = torch.unique(raw_edges[:, i])
            if len(edges) < 2:
                edges = torch.tensor([-1.0, 1.0])
            bins_list.append(edges)
        return bins_list

    # ----------------------------------------------------
    # Build model
    # ----------------------------------------------------
    def _build_model(self, k, n_bins, d_embed, d_block, dropout):
        bins_list = self._make_bins(n_bins)
        d_flatten = len(self.numeric_cols) * d_embed + sum(self.cat_cardinalities)
        m = nn.Sequential(
            PiecewiseEmbedFlat(bins_list, d_embed, self.cat_cardinalities),
            tabm.EnsembleView(k=k),
            tabm.LinearBatchEnsemble(d_flatten, d_block, k=k,
                                     scaling_init=('normal', 'ones')),
            nn.ReLU(),
            nn.Dropout(dropout),
            tabm.LinearBatchEnsemble(d_block, d_block, k=k,
                                     scaling_init='ones'),
            nn.ReLU(),
            nn.Dropout(dropout),
            tabm.LinearEnsemble(d_block, self.D_OUT, k=k),
        ).to(self.device)
        return m

    # ----------------------------------------------------
    # Fix seeds (python/numpy/torch/cuda) so init and training are reproducible
    # ----------------------------------------------------
    def _set_seed(self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ----------------------------------------------------
    # Scoring
    # ----------------------------------------------------
    def _predict_proba(self, model, loader, k):
        model.eval()
        preds = []
        with torch.no_grad():
            for bx, bc, _ in loader:
                p = model((bx.to(self.device), bc.to(self.device)))          # [B, K, 1]
                preds.append(torch.sigmoid(p).mean(dim=1).squeeze(-1).cpu())
        return torch.cat(preds).numpy() if preds else np.empty(0, dtype=np.float32)

    # ----------------------------------------------------
    # Single trial: train + score
    #   score = val_ks when gap in [0, gap_limit]; val_ks * penalty when under/overfitting
    #   maximize val_ks while keeping gap in [0, gap_limit]
    # ----------------------------------------------------
    def _run_trial(self, trial):
        k       = trial.suggest_categorical('K_PREDICTORS', [16, 32, 64])
        n_bins  = trial.suggest_categorical('N_BINS', [32, 48, 64, 96])
        d_embed = trial.suggest_categorical('D_EMBED', [8, 16, 24, 32])
        d_block = trial.suggest_categorical('D_BLOCK', [256, 384, 512])
        dropout = trial.suggest_float('DROPOUT', 0.1, 0.45)
        lr      = trial.suggest_float('LR', 5e-5, 3e-3, log=True)
        wd      = trial.suggest_float('WD', 1e-4, 2e-2, log=True)

        # Prevent OOM from huge combinations:
        #   - combo = K*D_BLOCK*D_EMBED controls LinearBatchEnsemble params/activations
        #   - emb_weight = N_BINS*D_EMBED controls the piecewise embedding intermediates
        #     (B * num numeric cols * N_BINS * D_EMBED is the main memory cost)
        combo      = k * d_block * d_embed
        emb_weight = n_bins * d_embed
        if combo >= 64 * 384 * 24 or emb_weight > 96 * 24:   # 2304
            print(f"[Trial {trial.number}] Pruning: combination too large "
                  f"K={k} D_BLOCK={d_block} D_EMBED={d_embed} "
                  f"N_BINS={n_bins} (combo={combo} emb_weight={emb_weight}), skipping")
            raise optuna.exceptions.TrialPruned()

        print(f"\n[Trial {trial.number}] start | "
              f"K={k} N_BINS={n_bins} D_EMBED={d_embed} "
              f"D_BLOCK={d_block} dropout={dropout:.3f} "
              f"lr={lr:.2e} wd={wd:.2e}")

        # Fix seed per trial (seed varies with trial.number but is reproducible)
        self._set_seed(self.random_state + trial.number)

        best_score = 0.0
        best_gap = 999.0
        best_val_ks = 0.0
        best_train_ks = 0.0
        best_epoch = 0
        no_improve = 0
        gap_exceed_cnt = 0
        best_val_ks_for_stop = 0.0

        model = None
        opt = None
        try:
            # Model build may OOM; keep it inside try; model/opt preset to None to avoid stale references in finally
            model = self._build_model(k, n_bins, d_embed, d_block, dropout)
            opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            crit = nn.BCEWithLogitsLoss()

            for epoch in range(self.max_epochs):
                # —— train ——
                model.train()
                for bx, bc, by in self.train_loader:
                    bx, bc, by = bx.to(self.device), bc.to(self.device), by.to(self.device)
                    opt.zero_grad()
                    loss = crit(model((bx, bc)), by.unsqueeze(1).expand(-1, k, -1))
                    loss.backward()
                    opt.step()

                # —— eval ——
                val_prob = self._predict_proba(model, self.val_loader, k)
                train_prob = self._predict_proba(model, self.train_loader_eval, k)

                val_ks = compute_ks(self.y_val, val_prob)
                train_ks = compute_ks(self.y_train, train_prob)
                gap = train_ks - val_ks   # overfitting = how much train exceeds val

                # Soft-constraint score: only for intermediate Optuna pruning reports
                #   gap ∈ [0, limit]：score = val_ks
                #   gap < 0 (underfitting): discount
                #   gap > limit (overfitting): discount
                if 0.0 <= gap <= self.gap_limit:
                    score = val_ks
                elif gap < 0.0:
                    score = val_ks * max(0.0, 1.0 - (-gap) / self.gap_limit)
                else:
                    score = val_ks * max(0.0, 1.0 - (gap - self.gap_limit) / self.gap_limit)

                print(f"  Epoch {epoch+1:02d} | "
                      f"Train KS: {train_ks:.4f} | "
                      f"Val KS: {val_ks:.4f} | "
                      f"Gap: {gap:.4f} (limit 0~{self.gap_limit}) | "
                      f"Score: {score:.4f}")

                # Only pick best from epochs with a compliant gap (user rule)
                # Non-compliant epochs do not compete, preventing overfit epochs from winning
                if 0.0 <= gap <= self.gap_limit and val_ks > best_val_ks:
                    best_val_ks  = val_ks
                    best_gap     = gap
                    best_train_ks = train_ks
                    best_epoch   = epoch + 1   # 1-indexed
                    best_score   = val_ks      # score=val_ks when compliant
                    # Write user_attrs immediately so pruned trials keep the best-so-far
                    trial.set_user_attr('best_score',    round(best_score, 4))
                    trial.set_user_attr('best_val_ks',   round(best_val_ks, 4))
                    trial.set_user_attr('best_train_ks', round(best_train_ks, 4))
                    trial.set_user_attr('best_gap',      round(best_gap, 4))
                    trial.set_user_attr('best_epoch',    best_epoch)

                # Early stop 1: no val_ks improvement
                if val_ks > best_val_ks_for_stop:
                    best_val_ks_for_stop = val_ks
                    no_improve = 0
                else:
                    no_improve += 1

                # Early stop 2: gap repeatedly over the limit
                if gap > self.gap_limit:
                    gap_exceed_cnt += 1
                else:
                    gap_exceed_cnt = 0

                trial.report(score, epoch)
                if trial.should_prune():
                    print(f"  [Trial {trial.number}] Optuna pruning, terminating early")
                    raise optuna.exceptions.TrialPruned()

                if no_improve >= self.patience:
                    print(f"  Early stop: no val_ks improvement for {self.patience} epochs")
                    break
                if gap_exceed_cnt >= self.gap_patience:
                    print(f"  Early stop: gap over limit for {self.gap_patience} epochs "
                          f"(current gap={gap:.4f}), discarding this parameter set")
                    break

        except optuna.exceptions.TrialPruned:
            raise
        except torch.cuda.OutOfMemoryError as e:
            # An OOM in one trial should not kill the study: prune it; finally clears memory
            print(f"\n[Trial {trial.number}] Warning: CUDA OOM, pruning this trial and continuing: {e}")
            raise optuna.exceptions.TrialPruned()
        except Exception as e:
            print(f"\n[Trial {trial.number}] Error: {type(e).__name__}: {e}")
            print(traceback.format_exc())
            raise
        finally:
            # Guard: model/opt may not exist (OOM during build) or be None
            try:
                if opt is not None:
                    opt.zero_grad(set_to_none=True)
            except Exception:
                pass
            # del None is legal; if already deleted in except we never get here (cleanup runs once in finally)
            try:
                del opt
            except UnboundLocalError:
                pass
            try:
                del model
            except UnboundLocalError:
                pass
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            gc.collect()
            print(f"[Trial {trial.number}] memory released")

        print(f"[Trial {trial.number}] done | "
              f"compliant best val KS: {best_val_ks:.4f} | gap: {best_gap:.4f}"
              + (" (no epoch with gap in [0,limit], best_val_ks=0)"
                 if best_val_ks == 0.0 else ""))

        # Return the highest val_ks among compliant epochs (0 if none)
        # This aligns Optuna's best_trial with "compliant gap + highest val_ks"
        trial.set_user_attr('best_score',    round(best_val_ks, 4))
        trial.set_user_attr('best_val_ks',   round(best_val_ks, 4))
        trial.set_user_attr('best_train_ks', round(best_train_ks, 4))
        trial.set_user_attr('best_gap',      round(best_gap, 4))
        trial.set_user_attr('best_epoch',    best_epoch)
        return best_val_ks

    # ----------------------------------------------------
    # Optuna search
    # ----------------------------------------------------
    def search(self, n_trials=None, timeout=None, gc_after=True):
        self.study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=12),
        )
        self.study.optimize(
            self._run_trial,
            n_trials=self.n_trials if n_trials is None else n_trials,
            timeout=self.timeout if timeout is None else timeout,
        )

        # Pick the best by scanning all trials (including pruned), requiring gap<=limit and highest best_val_ks
        # Do not rely only on study.best_trial (it ignores pruned trials and can miss good ones)
        bt = None
        for t in self.study.trials:
            ua = t.user_attrs
            bv = ua.get('best_val_ks')
            bg = ua.get('best_gap')
            if bv is None or bg is None:
                continue                       # skip trials without a recorded best
            if bg < 0 or bg > self.gap_limit:
                continue                        # gap must be in [0, limit]; reject under/overfitting
            if bt is None or bv > bt.user_attrs.get('best_val_ks', 0):
                bt = t

        # Fallback: no compliant trial, use study.best_trial
        if bt is None:
            bt = self.study.best_trial

        self.best_params    = dict(bt.params)
        self.best_val_ks    = bt.user_attrs.get('best_val_ks', 0.0)
        self.best_gap       = bt.user_attrs.get('best_gap', 0.0)
        self.best_train_ks  = bt.user_attrs.get('best_train_ks', 0.0)
        self.best_epoch     = bt.user_attrs.get('best_epoch', 0)
        self.best_trial_no  = bt.number

        print(f"\n{'='*60}")
        print(f"search done | best trial {bt.number}"
              f"{' (kept from pruning)' if bt.state == optuna.trial.TrialState.PRUNED else ''}")
        print(f"  params      : {self.best_params}")
        print(f"  val_ks      : {self.best_val_ks:.4f}")
        print(f"  train_ks    : {self.best_train_ks:.4f}")
        print(f"  gap         : {self.best_gap:.4f}  (limit {self.gap_limit})")
        print(f"  best_epoch  : {self.best_epoch}")
        print(f"{'='*60}")
        return self.best_params

    # ----------------------------------------------------
    # Refit with best params on train role, no early stop, run exactly epochs
    # ----------------------------------------------------
    def refit_final(self, epochs=None, params=None, verbose=True):
        p = self.best_params if params is None else params
        if p is None:
            raise RuntimeError("no best_params yet; call search() first or pass params=")

        k = p['K_PREDICTORS']
        n_bins = p['N_BINS']
        d_embed = p['D_EMBED']
        d_block = p['D_BLOCK']
        dropout = p['DROPOUT']
        lr = p['LR']
        wd = p['WD']
        epochs = self.best_epoch if epochs is None else epochs
        if epochs <= 0:
            print("\nwarning: no compliant epoch was found during search; "
                  "scoring the initialized model without training")

        print(f"\nrefit | params={p} | epochs={epochs}")

        # Use the same seed as the winning trial so val_ks is reproduced
        self._set_seed(self.random_state + (self.best_trial_no or 0))

        model = self._build_model(k, n_bins, d_embed, d_block, dropout)
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        crit = nn.BCEWithLogitsLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for bx, bc, by in self.train_loader:
                bx, bc, by = bx.to(self.device), bc.to(self.device), by.to(self.device)
                opt.zero_grad()
                loss = crit(model((bx, bc)), by.unsqueeze(1).expand(-1, k, -1))
                loss.backward()
                opt.step()
                total_loss += loss.item()

            val_prob = self._predict_proba(model, self.val_loader, k)
            train_prob = self._predict_proba(model, self.train_loader_eval, k)
            val_ks = compute_ks(self.y_val, val_prob)
            train_ks = compute_ks(self.y_train, train_prob)
            gap = train_ks - val_ks

            if verbose:
                print(f"Epoch {epoch+1:02d}/{epochs} | "
                      f"Loss: {total_loss/len(self.train_loader):.4f} | "
                      f"Train KS: {train_ks:.4f} | "
                      f"Val KS: {val_ks:.4f} | "
                      f"Gap: {gap:.4f}")

        if epochs <= 0:
            val_prob = self._predict_proba(model, self.val_loader, k)
            train_prob = self._predict_proba(model, self.train_loader_eval, k)
            val_ks = compute_ks(self.y_val, val_prob)
            train_ks = compute_ks(self.y_train, train_prob)
            gap = train_ks - val_ks

        self.model = model
        self.k = k
        self.final_val_ks = val_ks
        self.final_train_ks = train_ks
        self.final_gap = gap
        print(f"\nrefit done | val KS: {val_ks:.4f} | train KS: {train_ks:.4f} | "
              f"Gap: {gap:.4f}")
        return model

    # ----------------------------------------------------
    # Save model weights / scaler / bins / config to save_dir (current directory by default)
    # ----------------------------------------------------
    def save(self, save_dir='.'):
        if self.model is None:
            raise RuntimeError("refit_final() has not been called; no model to save")
        os.makedirs(save_dir, exist_ok=True)
        p = self.best_params
        n_bins  = p['N_BINS']
        d_embed = p['D_EMBED']
        bins_list = self._make_bins(n_bins)   # recompute to stay consistent with the model

        # 1. Model weights
        torch.save(self.model.state_dict(),
                   os.path.join(save_dir, 'model_state.pth'))
        # 2. scaler
        with open(os.path.join(save_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        # 3. bins_list
        torch.save(bins_list, os.path.join(save_dir, 'bins_list.pt'))
        # 4. Hyperparameter config - only fields needed for scoring / rebuilding the model
        #    Training-only info (flagy/role/gap/ks) is not stored, so new unlabeled samples can be scored
        config = {
            'feature_cols' : self.feature_cols,
            'numeric_cols' : self.numeric_cols,
            'categorical_cols': self.categorical_cols,
            'cat_vocabularies': self.cat_vocabularies,
            'K_PREDICTORS' : p['K_PREDICTORS'],
            'D_IN'         : self.D_IN,  # raw count of numeric + categorical features
            'D_OUT'        : self.D_OUT,
            'N_BINS'       : n_bins,
            'D_EMBED'      : d_embed,
            'D_FLATTEN'    : len(self.numeric_cols) * d_embed + sum(self.cat_cardinalities),
            'D_BLOCK'      : p['D_BLOCK'],
            'DROPOUT'      : p['DROPOUT'],
            'LR'           : p['LR'],
            'WD'           : p['WD'],
            'EPOCHS'       : self.best_epoch,           
        }

        with open(os.path.join(save_dir, 'config.pkl'), 'wb') as f:
            pickle.dump(config, f)

        print(f"saved to {os.path.abspath(save_dir)}:"
              "model_state.pth / scaler.pkl / bins_list.pt / config.pkl")
        return save_dir

    # ----------------------------------------------------
    # Score any df (scaled with the train scaler)
    # ----------------------------------------------------
    def predict(self, df, prob_col=None):
        if self.model is None:
            raise RuntimeError("no trained model yet; call refit_final() first")
        Xs = numeric_features(df, self.numeric_cols)
        if self.scaler is not None and len(df):
            Xs = self.scaler.transform(Xs)
        X_cat = categorical_features(df, self.cat_vocabularies)
        dummy_y = np.zeros(len(df), dtype=np.float32)
        loader = feature_loader(Xs, X_cat, dummy_y, self.batch_size)
        probs = self._predict_proba(self.model, loader, self.k)

        if prob_col is not None:
            df = df.copy()
            df[prob_col] = probs
            return df, probs
        return probs

    # ----------------------------------------------------
    # Compute KS on a validation df (for df2)
    # ----------------------------------------------------
    def evaluate(self, df, target_col=None, prob_col=None):
        target_col = target_col or self.target_col
        probs = self.predict(df)
        ks = compute_ks(df[target_col].values, probs)
        print(f"validation KS: {ks:.4f}  (n={len(df):,}, bad rate "
              f"{df[target_col].mean():.4f})")
        if prob_col is not None:
            df = df.copy()
            df[prob_col] = probs
            return df, ks
        return ks

    # ----------------------------------------------------
    # Score the training df (with role), return df + role + tabm_prob
    #   directly feeds batch_group_auc_ks(df, 'role', 'flagy', ['tabm_prob'])
    # ----------------------------------------------------
    def score_df(self, prob_col='tabm_prob'):
        if self.model is None:
            raise RuntimeError("no trained model yet; call refit_final() first")
        out = self.df_split.copy()
        probs = self.predict(out)
        out[prob_col] = probs
        return out


# ─────────────────────────────────────────────────────────────
# Platform entry point: internal split -> search -> train -> AUC+KS output
def run_pipeline(df, feature_cols, eval_fn=None, target_col='flagy',
                 prob_col='tabm_prob', role_col='role', *, test_ratio=0.3, **kwargs):
    """
    Stratify the platform-assigned modeling sample into an internal validation set,

    Parameters
    ----
    df           : platform-assigned modeling sample (with label). Independent evaluation samples are scored via predict after training.
    test_ratio   : internal validation fraction, default 0.3, in (0, 1)
    feature_cols : feature columns
    categorical_cols : categorical columns can be set via kwargs, especially integer-encoded ones
    eval_fn      : your batch evaluation function, signature (df, role_col, target_col, prob_cols)
                   e.g. batch_group_auc_ks(df1, 'role', 'flagy', ['tabm_prob'])
                   pass None to skip automatic evaluation and call eval_fn yourself
    target_col   : label column name (default 'flagy')
    prob_col     : output probability column name (default 'tabm_prob')
    role_col     : role column name (default 'role')
    **kwargs     : forwarded to TabMAuto (device / gap_limit / n_trials / timeout, etc.)

    Returns
    ----
    (searcher, scored_df, eval_result)
    """
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be in (0, 1) and represent the internal validation fraction")
    print(f"\ninternal validation fraction = {test_ratio:.1%}")

    save_dir = kwargs.pop('save_dir', '.')   # remaining kwargs go to TabMAuto
    searcher = TabMAuto(
        df_train=df,
        feature_cols=feature_cols,
        target_col=target_col,
        test_ratio=test_ratio,
        role_col=role_col,
        **kwargs,
    )
    searcher.search()
    searcher.refit_final(epochs=None)
    searcher.save(save_dir=save_dir)         # save to disk (current directory by default)

    scored_df = searcher.score_df(prob_col=prob_col)

    eval_result = None
    if eval_fn is not None:
        print(f"\n{'='*60}\ncalling eval_fn -> train / val AUC + KS")
        eval_result = eval_fn(scored_df, role_col, target_col, [prob_col])
        print(f"{'='*60}")
    else:
        print("\nNo eval_fn passed; scored_df already has role + tabm_prob, "
              "you can call batch_group_auc_ks(scored_df, 'role', 'flagy', "
              f"['{prob_col}'])")

    return searcher, scored_df, eval_result


# ─────────────────────────────────────────────────────────────
# Load a saved model for direct scoring (no need to rebuild TabMAuto / re-split)
# ─────────────────────────────────────────────────────────────
class LoadedTabM:
    """TabM loaded from disk: predict / evaluate only, no further training."""
    def __init__(self, model, scaler, config, device, k, cat_vocabularies=None):
        self.model = model
        self.scaler = scaler
        self.config = config
        self.device = device
        self.k = k
        self.feature_cols = config['feature_cols']
        self.numeric_cols = config.get('numeric_cols', self.feature_cols)
        self.cat_vocabularies = (
            config.get('cat_vocabularies', {}) if cat_vocabularies is None else cat_vocabularies
        )
        self.target_col = config.get('target_col', 'flagy')

    def predict(self, df, prob_col=None, batch_size=4096):
        Xs = numeric_features(df, self.numeric_cols)
        if self.scaler is not None and len(df):
            Xs = self.scaler.transform(Xs)
        X_cat = categorical_features(df, self.cat_vocabularies)
        dummy_y = np.zeros(len(df), dtype=np.float32)
        loader = feature_loader(Xs, X_cat, dummy_y, batch_size)
        self.model.eval()
        preds = []
        with torch.no_grad():
            for bx, bc, _ in loader:
                p = self.model((bx.to(self.device), bc.to(self.device)))
                preds.append(torch.sigmoid(p).mean(dim=1).squeeze(-1).cpu())
        probs = torch.cat(preds).numpy() if preds else np.empty(0, dtype=np.float32)
        if prob_col is not None:
            df = df.copy()
            df[prob_col] = probs
            return df, probs
        return probs

    def evaluate(self, df, target_col=None, prob_col=None):
        target_col = target_col or self.target_col
        probs = self.predict(df)
        ks = compute_ks(df[target_col].values, probs)
        print(f"validation KS: {ks:.4f}  (n={len(df):,}, bad rate "
              f"{df[target_col].mean():.4f})")
        if prob_col is not None:
            df = df.copy()
            df[prob_col] = probs
            return df, ks
        return ks


def load_tabm(save_dir='.', device=None):
    """
    Load a saved TabM from save_dir (model_state.pth / scaler.pkl /
    bins_list.pt / config.pkl) and return a LoadedTabM object.
    Usage: m = load_tabm('.'); df['prob'] = m.predict(df)
    """
    dev = torch.device(device) if device else torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu')

    with open(os.path.join(save_dir, 'config.pkl'), 'rb') as f:
        cfg = pickle.load(f)
    with open(os.path.join(save_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    bins_list = torch.load(os.path.join(save_dir, 'bins_list.pt'))

    k         = cfg['K_PREDICTORS']
    d_flatten = cfg['D_FLATTEN']
    d_block   = cfg['D_BLOCK']
    d_embed   = cfg['D_EMBED']
    dropout   = cfg['DROPOUT']
    cat_vocabularies = cfg.get('cat_vocabularies', {})
    # Compatibility with V5 models that saved category vocabularies separately.
    vocab_filename = cfg.get('cat_vocabularies_file')
    if vocab_filename is not None:
        with open(os.path.join(save_dir, vocab_filename), 'rb') as f:
            cat_vocabularies = pickle.load(f)
    cat_cardinalities = [len(vocabulary) + 1 for vocabulary in cat_vocabularies.values()]
    model = nn.Sequential(
        PiecewiseEmbedFlat(bins_list, d_embed, cat_cardinalities),
        tabm.EnsembleView(k=k),
        tabm.LinearBatchEnsemble(d_flatten, d_block, k=k,
                                scaling_init=('normal', 'ones')),
        nn.ReLU(),
        nn.Dropout(dropout),
        tabm.LinearBatchEnsemble(d_block, d_block, k=k, scaling_init='ones'),
        nn.ReLU(),
        nn.Dropout(dropout),
        tabm.LinearEnsemble(d_block, cfg['D_OUT'], k=k),
    ).to(dev)
    model.load_state_dict(torch.load(
        os.path.join(save_dir, 'model_state.pth'), map_location=dev))
    model.eval()
    print(f"loaded model from {os.path.abspath(save_dir)} | device={dev} | "
          f"K={k} D_BLOCK={d_block} D_EMBED={d_embed} N_BINS={cfg['N_BINS']}")
    return LoadedTabM(model, scaler, cfg, dev, k, cat_vocabularies=cat_vocabularies)
