"""
scd_paper.benchmark_ae -- OOD re-embedding benchmark for the autoencoder family:
SCD, trained by the scdae package (scdae.SCDAE), and the VAE, MICAE and MECAE
baselines (scd_paper.models).

Every method trains two sets of replicates per dataset: one on all points
(seed 42) and one on the split's training points only (seed 43). Both embed
all points.

    python -m scd_paper.benchmark_ae --datasets heme pancreas tcga_gtex

Output (in --out_dir):
    benchmark_embeddings_{dataset}_ae{tag}_nc{NC}.{json,mat}
    models/    trained models; SCD as scd_{dataset}_{full,ood}.npz (scdae.SCDAE.load)
"""

import argparse
import fnmatch
import os
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

import jax  # noqa: E402
import scdae  # noqa: E402
from jax.example_libraries import stax  # noqa: E402

from .data import DATASETS, load_dataset  # noqa: E402
from .fileio import save_embeddings  # noqa: E402
from .metrics_inline import evaluate_consistency  # noqa: E402
from .models import JaxCurvatureAE, JaxVAE  # noqa: E402
from .parallel import run_concurrent, split_gpus, visible_gpus  # noqa: E402

# ──────────────────────────────────────────────────
# JAX run_* wrappers (one call trains all reps in parallel)
# ──────────────────────────────────────────────────

# Set from the command line by main()
ENC_WIDTHS = (200, 400, 200)
DEC_WIDTHS = (200, 400, 200)
MAX_EPOCHS = 20000
VAL_FRAC = 0.1
K_STEPS = 500
N_REPS = 10
VMAP_REPS = None   # default = N_REPS (one chunk). Set via --vmap_reps.
PATIENCE = 2000
SHOW_PROGRESS = True  # toggle per-rep progress bars during training
MODEL_DIR = 'models'
SAVE_MODELS = True
SCD_FAST = False     # True: SCD with closed-form derivatives (scdae.SCDAE(fast=True))
CONCURRENT = 'auto'   # train the split and full models at the same time on separate GPUs


def _concurrent_gpu_groups():
    """GPU groups for the split and the full model if they are to train at the same
    time (--concurrent auto and at least two visible GPUs), else None."""
    return split_gpus(visible_gpus(), 2) if CONCURRENT != 'off' else None


def _run_pair(function, split_kwargs, full_kwargs, groups):
    """function(**split_kwargs) and function(**full_kwargs) at the same time, each in
    a worker process on its own GPU group. Returns (split result, full result)."""
    name = f"scd_paper.benchmark_ae:{function.__name__}"   # (__name__ is "__main__" under python -m)
    jobs = [dict(function=name, kwargs=split_kwargs), dict(function=name, kwargs=full_kwargs)]
    out_dir = os.path.dirname(MODEL_DIR)
    return run_concurrent(jobs, groups, workdir=out_dir or None,
                          log_prefix=os.path.join(out_dir or '.', 'worker'))


def _info(full, split):
    """Per-replicate best step and validation error of the full and the split model."""
    return {'best_epoch_full': full['best_epoch'], 'best_epoch_split': split['best_epoch'],
            'best_val_full': full['best_val'], 'best_val_split': split['best_val']}


def train_baseline(model, kwargs, train):
    """Train the replicates of a baseline autoencoder and embed all points.

    model: "JaxVAE" or "JaxCurvatureAE" (scd_paper.models); kwargs: its constructor
    arguments (f_act may be given as "relu" or "softplus"); train: the arguments
    of its train(). Returns {"embs", "best_epoch", "best_val"}.
    """
    kwargs = dict(kwargs)
    if isinstance(kwargs.get('f_act'), str):
        kwargs['f_act'] = {'relu': stax.Relu, 'softplus': stax.Softplus}[kwargs['f_act']]
    m = {'JaxVAE': JaxVAE, 'JaxCurvatureAE': JaxCurvatureAE}[model](**kwargs)
    embs = m.train(**train)
    return {'embs': np.asarray(embs), 'best_epoch': np.asarray(m.best_epoch_per_rep),
            'best_val': np.asarray(m.best_val_per_rep)}


def train_scd(X, train_idx, seed, settings, save_path=None):
    """Train SCD replicates, scdae.SCDAE(random_state=seed, **settings), on the rows
    train_idx of X, and embed all rows of X.

    X is used as given (scale=False): the inputs in data/ are already scaled to a
    mean squared norm of 100. Saves the model to save_path (an .npz file read by
    scdae.SCDAE.load) if given. Returns {"embs": (n_replicates, n, n_components),
    "best_epoch", "best_val"}.
    """
    model = scdae.SCDAE(random_state=seed, scale=False, **settings).fit(X[train_idx])
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        model.save(save_path)
    return {'embs': model.transform(X, replicate='all'), 'best_epoch': model.best_epoch_,
            'best_val': model.validation_loss_}


def run_scd(X_all, train_idx, ood_idx, seed, n_components=3, seed_split=None, ftype='default', *,
            loss_weights, off_manifold_radius, **kw):
    """SCD (scdae.SCDAE) with the given loss weights (square roots, scdae.TERM_NAMES
    order) and off-manifold radius, and this run's training settings: replicates
    trained on all points (seed) and on train_idx only (seed_split).
    Returns (embs_all, embs_split, info); embeddings have shape (n_reps, N, nc).
    """
    if seed_split is None:
        seed_split = seed + 1
    settings = dict(n_components=n_components, loss_weights=[float(w) for w in loss_weights],
                    encoder_widths=tuple(ENC_WIDTHS), decoder_widths=tuple(DEC_WIDTHS),
                    off_manifold_radius=float(off_manifold_radius), n_replicates=N_REPS,
                    max_epochs=MAX_EPOCHS, patience=PATIENCE, validation_fraction=VAL_FRAC,
                    learning_rate=1e-4, steps_per_call=K_STEPS, fast=SCD_FAST, verbose=SHOW_PROGRESS)
    X = np.asarray(X_all, dtype=np.float32)
    save_path = lambda ttype: os.path.join(MODEL_DIR, f"scd_{ftype}_{ttype}.npz") if SAVE_MODELS else None
    split_kw = dict(X=X, train_idx=np.asarray(train_idx), seed=seed_split, settings=settings,
                    save_path=save_path('ood'))
    full_kw = dict(X=X, train_idx=np.arange(len(X)), seed=seed, settings=settings,
                   save_path=save_path('full'))
    groups = _concurrent_gpu_groups()
    if groups is not None:
        split, full = _run_pair(train_scd, split_kw, full_kw, groups)
    else:
        if SHOW_PROGRESS:
            print("  [split training]", flush=True)
        split = train_scd(**split_kw)
        if SHOW_PROGRESS:
            print("  [full training]", flush=True)
        full = train_scd(**full_kw)
    return full['embs'], split['embs'], _info(full, split)


def _run_jax_ae(model_class, X_all, train_idx, ood_idx, seed,
                n_components=3, seed_split=None, vmap_reps=None,
                enc_layers=None, dec_layers=None, **model_kwargs):
    """Train n_reps replicates in chunks of vmap_reps, both on full data and
    on train-only. Returns (embs_all, embs_split, info); embeddings have shape
    (n_reps, N, nc).

    If vmap_reps is None, falls back to the module-level VMAP_REPS (from CLI),
    which in turn falls back to N_REPS (one chunk, all reps in parallel).
    """
    if seed_split is None:
        seed_split = seed + 1
    if enc_layers is None:
        enc_layers = ENC_WIDTHS
    if dec_layers is None:
        dec_layers = DEC_WIDTHS
    # Resolve vmap_reps: per-method override > CLI global > default (= N_REPS)
    if vmap_reps is None:
        vmap_reps = VMAP_REPS if VMAP_REPS is not None else N_REPS

    input_dim = X_all.shape[1]
    X_np = np.asarray(X_all, dtype=np.float32)
    train_idx_np = np.asarray(train_idx)
    ood_idx_np = np.asarray(ood_idx)
    full_idx_np = np.arange(len(X_np))

    common_kwargs = dict(
        save_dir=MODEL_DIR, save_models=SAVE_MODELS,
        encoder_widths=enc_layers, decoder_widths=dec_layers,
        input_dim=input_dim, latent_dim=n_components,
        n_reps=N_REPS, vmap_reps=vmap_reps,
        K_steps=K_STEPS, PATIENCE=PATIENCE,
    )

    groups = _concurrent_gpu_groups()
    if groups is not None:
        # both models at once, each on half of the GPUs (identical models / settings)
        acts = {id(stax.Relu): 'relu', id(stax.Softplus): 'softplus'}
        kw = dict(common_kwargs, **model_kwargs)
        if 'f_act' in kw:
            kw['f_act'] = acts[id(kw['f_act'])]
        tr_common = dict(data=X_np, ind_val=ood_idx_np, val_frac=VAL_FRAC, num_epochs=MAX_EPOCHS,
                         show_progress=False)
        r_split, r_full = _run_pair(
            train_baseline,
            dict(model=model_class.__name__, kwargs=dict(kw, rng_seed=seed_split),
                 train=dict(tr_common, ind_train=train_idx_np, ttype='ood')),
            dict(model=model_class.__name__, kwargs=dict(kw, rng_seed=seed),
                 train=dict(tr_common, ind_train=full_idx_np, ttype='full')),
            groups)
        return r_full['embs'], r_split['embs'], _info(r_full, r_split)

    # Split embedding: train only on train_idx
    model_split = model_class(rng_seed=seed_split, **common_kwargs, **model_kwargs)
    if SHOW_PROGRESS:
        print("  [split training]", flush=True)
    embs_split = model_split.train(
        X_np, ind_train=train_idx_np, ind_val=ood_idx_np,
        val_frac=VAL_FRAC, num_epochs=MAX_EPOCHS,
        show_progress=SHOW_PROGRESS, ttype='ood'
    )

    # Full embedding: train on all points
    model_full = model_class(rng_seed=seed, **common_kwargs, **model_kwargs)
    if SHOW_PROGRESS:
        print("  [full training]", flush=True)
    embs_all = model_full.train(
        X_np, ind_train=full_idx_np, ind_val=ood_idx_np,
        val_frac=VAL_FRAC, num_epochs=MAX_EPOCHS,
        show_progress=SHOW_PROGRESS, ttype='full'
    )

    # Per-rep best_epoch for full and split trainings
    info = {
        'best_epoch_full':  np.asarray(model_full.best_epoch_per_rep),
        'best_epoch_split': np.asarray(model_split.best_epoch_per_rep),
        'best_val_full':    np.asarray(model_full.best_val_per_rep),
        'best_val_split':   np.asarray(model_split.best_val_per_rep),
    }

    # embeddings shape (n_reps, N, latent_dim)
    return np.asarray(embs_all), np.asarray(embs_split), info


def run_vae_jax(X_all, train_idx, ood_idx, seed, n_components=3, beta=1.0,
                enc_layers=None, dec_layers=None, activation='relu',
                seed_split=None, vmap_reps=None, ftype='default', sub_idx=[], **kw):
    f_act = {'relu': stax.Relu, 'softplus': stax.Softplus}[activation]
    return _run_jax_ae(
        JaxVAE, X_all, train_idx, ood_idx, seed,
        n_components=n_components, seed_split=seed_split, vmap_reps=vmap_reps, 
        enc_layers=enc_layers, dec_layers=dec_layers,
        hparams=(beta,), fname='vae_'+ftype, f_act=f_act, sub_idx=sub_idx,
    )  # returns (embs_all, embs_split, info)


def run_micae_jax(X_all, train_idx, ood_idx, seed, n_components=3, alpha=0.01,
                  enc_layers=None, dec_layers=None, activation='softplus',
                  seed_split=None, vmap_reps=None, ftype='default', sub_idx=[], **kw):
    f_act = {'relu': stax.Relu, 'softplus': stax.Softplus}[activation]
    return _run_jax_ae(
        JaxCurvatureAE, X_all, train_idx, ood_idx, seed,
        n_components=n_components, seed_split=seed_split, vmap_reps=vmap_reps,
        enc_layers=enc_layers, dec_layers=dec_layers,
        hparams=(alpha,), fname='micae_'+ftype, f_act=f_act, sub_idx=sub_idx,
        curvature_type='intrinsic',
    )


def run_mecae_jax(X_all, train_idx, ood_idx, seed, n_components=3, alpha=0.01,
                  enc_layers=None, dec_layers=None, activation='softplus',
                  seed_split=None, vmap_reps=None, ftype='default', sub_idx=[], **kw):
    f_act = {'relu': stax.Relu, 'softplus': stax.Softplus}[activation]
    return _run_jax_ae(
        JaxCurvatureAE, X_all, train_idx, ood_idx, seed,
        n_components=n_components, seed_split=seed_split, vmap_reps=vmap_reps,
        enc_layers=enc_layers, dec_layers=dec_layers,
        hparams=(alpha,), fname='mecae_'+ftype, f_act=f_act, sub_idx=sub_idx,
        curvature_type='extrinsic',
    )


# ──────────────────────────────────────────────────
# METHODS registry (AE-only)
# ──────────────────────────────────────────────────

METHODS = [
    # SCD (scdae.SCDAE): the paper's loss weights (square roots, in scdae.TERM_NAMES order)
    # and off-manifold radius
    ('SCD',                   run_scd,            {'loss_weights': [20, 200, 2, 5, 5, 0, 5, 5, 1, 1, 10],
                                                   'off_manifold_radius': 20.0}),

    # JAX VAE — beta sweep
    ('VAE_relu_b01',                run_vae_jax,         {'beta': 0.1, 'activation':'relu'}),
    ('VAE_relu_b05',                run_vae_jax,         {'beta': 0.5, 'activation':'relu'}),
    ('VAE_relu_b1',                 run_vae_jax,         {'beta': 1.0, 'activation':'relu'}),
    ('VAE_relu_b2',                 run_vae_jax,         {'beta': 2.0, 'activation':'relu'}),
    ('VAE_relu_b4',                 run_vae_jax,         {'beta': 4.0, 'activation':'relu'}),
    ('VAE_relu_b8',                 run_vae_jax,         {'beta': 8.0, 'activation':'relu'}),
    ('VAE_relu_b16',                 run_vae_jax,         {'beta': 16.0, 'activation':'relu'}),
    ('VAE_sp_b01',                run_vae_jax,         {'beta': 0.1, 'activation':'softplus'}),
    ('VAE_sp_b05',                run_vae_jax,         {'beta': 0.5, 'activation':'softplus'}),
    ('VAE_sp_b1',                 run_vae_jax,         {'beta': 1.0, 'activation':'softplus'}),
    ('VAE_sp_b2',                 run_vae_jax,         {'beta': 2.0, 'activation':'softplus'}),
    ('VAE_sp_b4',                 run_vae_jax,         {'beta': 4.0, 'activation':'softplus'}),
    ('VAE_sp_b8',                 run_vae_jax,         {'beta': 8.0, 'activation':'softplus'}),
    ('VAE_sp_b16',                 run_vae_jax,         {'beta': 16.0, 'activation':'softplus'}),

    # JAX MICAE — alpha sweep
    ('MICAE_sp_a0001',            run_micae_jax,       {'alpha': 0.001, 'activation':'softplus'}),
    ('MICAE_sp_a001',             run_micae_jax,       {'alpha': 0.01, 'activation':'softplus'}),
    ('MICAE_sp_a005',             run_micae_jax,       {'alpha': 0.05, 'activation':'softplus'}),
    ('MICAE_sp_a01',              run_micae_jax,       {'alpha': 0.1, 'activation':'softplus'}),
    ('MICAE_sp_a05',              run_micae_jax,       {'alpha': 0.5, 'activation':'softplus'}),
    ('MICAE_sp_a1',               run_micae_jax,       {'alpha': 1, 'activation':'softplus'}),
    ('MICAE_sp_a5',               run_micae_jax,       {'alpha': 5, 'activation':'softplus'}),

    # JAX MECAE — alpha sweep
    ('MECAE_sp_a0001',            run_mecae_jax,       {'alpha': 0.001, 'activation':'softplus'}),
    ('MECAE_sp_a001',             run_mecae_jax,       {'alpha': 0.01, 'activation':'softplus'}),
    ('MECAE_sp_a005',             run_mecae_jax,       {'alpha': 0.05, 'activation':'softplus'}),
    ('MECAE_sp_a01',              run_mecae_jax,       {'alpha': 0.1, 'activation':'softplus'}),
    ('MECAE_sp_a05',              run_mecae_jax,       {'alpha': 0.5, 'activation':'softplus'}),
    ('MECAE_sp_a1',               run_mecae_jax,       {'alpha': 1, 'activation':'softplus'}),
    ('MECAE_sp_a5',               run_mecae_jax,       {'alpha': 5, 'activation':'softplus'}),
]



def main(argv=None):
    global N_REPS, VMAP_REPS, MAX_EPOCHS, VAL_FRAC, K_STEPS, PATIENCE
    global SHOW_PROGRESS, ENC_WIDTHS, DEC_WIDTHS, MODEL_DIR, SAVE_MODELS, SCD_FAST, CONCURRENT
    parser = argparse.ArgumentParser(
        description="OOD re-embedding benchmark of the autoencoder family (SCD via scdae; VAE, MICAE, MECAE)")
    parser.add_argument("--datasets", type=str, nargs="+", default=["heme"],
                        choices=list(DATASETS.keys()))
    parser.add_argument("--methods", type=str, nargs="+", default=None,
                        help="Method names or glob patterns (default: all). e.g. SCD 'VAE_*'")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--tag", type=str, default="",
                        help="Suffix added to output filenames (e.g. _gpu0).")
    parser.add_argument("--n_components", type=int, default=3)
    parser.add_argument("--subsample", type=int, default=10000, help="0 = use all points")
    parser.add_argument("--n_reps", type=int, default=10)
    parser.add_argument("--vmap_reps", type=int, default=None,
                        help="baseline autoencoders: replicates trained at a time (default: all)")
    parser.add_argument("--max_epochs", type=int, default=30000)
    parser.add_argument("--K_steps", type=int, default=100)
    parser.add_argument("--patience", type=int, default=2000)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--enc_layers", type=int, nargs="+", default=[200, 400, 200])
    parser.add_argument("--dec_layers", type=int, nargs="+", default=[200, 400, 200])
    parser.add_argument("--no_save_models", action="store_true",
                        help="Do not write per-method model checkpoints.")
    parser.add_argument("--no_progress", action="store_true")
    parser.add_argument("--fast", action="store_true",
                        help="SCD: closed-form Jacobians and Hessians (scdae.SCDAE(fast=True))")
    parser.add_argument("--compile_cache", default=None,
                        help="directory for a persistent XLA compilation cache (or set $SCD_COMPILE_CACHE)")
    parser.add_argument("--concurrent", choices=["auto", "off"], default="auto",
                        help="auto: with >=2 visible GPUs, train each method's split and full models "
                             "at the same time on separate halves of the GPUs")
    args = parser.parse_args(argv)

    NC = args.n_components
    N_REPS = args.n_reps
    VMAP_REPS = args.vmap_reps
    MAX_EPOCHS = args.max_epochs
    VAL_FRAC = args.val_frac
    K_STEPS = args.K_steps
    PATIENCE = args.patience
    SHOW_PROGRESS = not args.no_progress
    ENC_WIDTHS = tuple(args.enc_layers)
    DEC_WIDTHS = tuple(args.dec_layers)
    os.makedirs(args.out_dir, exist_ok=True)
    MODEL_DIR = os.path.join(args.out_dir, "models")
    SAVE_MODELS = not args.no_save_models
    SCD_FAST = args.fast
    CONCURRENT = args.concurrent
    if args.compile_cache:
        from .models import enable_compile_cache
        enable_compile_cache(args.compile_cache)

    methods = METHODS
    if args.methods:
        methods = [m for m in METHODS if any(fnmatch.fnmatch(m[0], p) for p in args.methods)]
        if not methods:
            raise SystemExit(f"No methods match {args.methods}")

    print(f"Settings: {vars(args)}", flush=True)
    print(f"Methods: {[m[0] for m in methods]}", flush=True)
    print(f"scdae {scdae.__version__}, jax {jax.__version__}", flush=True)
    if CONCURRENT != "off" and split_gpus(visible_gpus(), 2):
        print(f"GPUs {visible_gpus()}: split/full models train concurrently on {split_gpus(visible_gpus(), 2)}", flush=True)
    else:
        print(f"JAX devices: {jax.devices()}", flush=True)

    for DATASET in args.datasets:
        print(f"\n{'#'*70}\n# DATASET: {DATASET}\n{'#'*70}", flush=True)
        ds = load_dataset(DATASET, args.data_dir, args.subsample)
        X, L_day, L_type, sub_idx, splits = ds.X, ds.L_day, ds.L_type, ds.sub_idx, ds.splits
        print(f"Data shape: {X.shape}", flush=True)
        for sn, (tr, od) in splits.items():
            print(f"  Split '{sn}': train={len(tr)}, ood={len(od)}", flush=True)

        results, embeddings = {}, {}
        for method_name, method_fn, method_kw in methods:
            results[method_name] = {}
            embeddings[method_name] = {}
            for split_name, (train_idx, ood_idx) in splits.items():
                print(f"\n{'='*60}\n[{DATASET}] Method: {method_name} | Split: {split_name}", flush=True)
                rep_results, rep_embeddings = [], []
                t0 = time.time()
                try:
                    embs_all, embs_split, info = method_fn(
                        X, train_idx, ood_idx, seed=42,
                        n_components=NC, seed_split=43,
                        ftype=DATASET, sub_idx=sub_idx, **method_kw)
                    elapsed = time.time() - t0
                    per_rep_time = elapsed / N_REPS
                    for rep in range(N_REPS):
                        emb_all = np.asarray(embs_all[rep])
                        emb_split = np.asarray(embs_split[rep])
                        metrics = evaluate_consistency(emb_all, emb_split, train_idx, ood_idx)
                        metrics.update(time_s=per_rep_time, success=True, actual_nc=emb_all.shape[1],
                                       best_epoch_full=int(info["best_epoch_full"][rep]),
                                       best_epoch_split=int(info["best_epoch_split"][rep]))
                        rep_results.append(metrics)
                        rep_embeddings.append({"emb_all": emb_all.astype(np.float32),
                                               "emb_split": emb_split.astype(np.float32)})
                        print(f"  Rep {rep}: spear={metrics['spearman_r']:.3f}  "
                              f"knn50={metrics['knn_overlap_k50']:.3f}  "
                              f"best_ep=[full={metrics['best_epoch_full']}, "
                              f"split={metrics['best_epoch_split']}]", flush=True)
                    print(f"  Total wall time for {N_REPS} reps: {elapsed:.1f}s", flush=True)
                except Exception as e:  # keep going; record the failure
                    import traceback
                    traceback.print_exc()
                    print(f"  FAILED -- {e}", flush=True)
                    rep_results = [{"success": False, "error": str(e)}] * N_REPS
                    rep_embeddings = [None] * N_REPS
                results[method_name][split_name] = rep_results
                embeddings[method_name][split_name] = rep_embeddings

        stem = os.path.join(args.out_dir, f"benchmark_embeddings_{DATASET}_ae{args.tag}_nc{NC}")
        save_embeddings(stem, results, embeddings, [m[0] for m in methods], splits,
                        L_day, L_type, NC, N_REPS)


if __name__ == "__main__":
    main()
