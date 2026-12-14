"""The baseline autoencoders of the OOD benchmark, in JAX: the VAE (JaxVAE) and
the minimum-curvature autoencoders MICAE and MECAE (JaxCurvatureAE). SCD is
trained by the scdae package (see scd_paper.benchmark_ae).

AE_base.train() trains n_reps independent replicates of a model, vmap_reps at
a time (jax.vmap over replicates; K_steps full-batch steps per compiled call,
jax.lax.scan). Each replicate has its own initial weights, optimizer state
and random stream. A fraction val_frac of the training points is held out:
each replicate keeps the weights with the lowest held-out reconstruction
error and stops once that has not improved for PATIENCE steps. With several
visible GPUs, the replicates are spread over them. train() returns the
embeddings of all points, shape (n_reps, N, latent_dim).
"""
import time
import functools
import jax
import jax.numpy as jnp
from jax.example_libraries import stax
import optax
import numpy as np
import os
from scipy import io

jax.config.update("jax_enable_x64", False)


# ──────────────────────────────────────────────────
# Module-level caches (shared across all AE instances)
# ──────────────────────────────────────────────────

_NETWORK_CACHE = {}   # (tuple(widths), output_dim, id(f_act)) -> (init_fn, apply_fn)
_OPTIMIZER_CACHE = {} # lr -> (init_fn, update_fn)


def enable_compile_cache(path=None):
    """Store compiled XLA programs on disk and reuse them in later runs (also
    those of scdae, in the same process). Directory: ``path`` or
    ``$SCD_COMPILE_CACHE``; nothing is written unless one is given."""
    import os
    path = path or os.environ.get("SCD_COMPILE_CACHE")
    if not path:
        return None
    os.makedirs(path, exist_ok=True)
    os.environ["SCD_COMPILE_CACHE"] = path          # inherited by worker processes
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    return path


enable_compile_cache()


def _build_or_get_dense(widths, output_dim, f_act):
    """Cache stax (init, apply) by architecture so the same Python objects
    are reused across instances. JIT cache hits depend on this."""
    key = (tuple(widths), int(output_dim), id(f_act))
    if key not in _NETWORK_CACHE:
        layers = []
        for lw in widths:
            layers += [stax.Dense(lw), f_act]
        layers += [stax.Dense(output_dim)]
        _NETWORK_CACHE[key] = stax.serial(*layers)
    return _NETWORK_CACHE[key]


def _build_or_get_optimizer(lr):
    """Cache optax optimizer so the same update_fn is reused across instances."""
    key = float(lr)
    if key not in _OPTIMIZER_CACHE:
        opt = optax.chain(
            optax.adamw(learning_rate=lr, eps=1e-8, b1=0.95, b2=0.99, weight_decay=1e-6)
        )
        opt = optax.apply_if_finite(opt, max_consecutive_errors=20)
        _OPTIMIZER_CACHE[key] = opt
    return _OPTIMIZER_CACHE[key]


# ──────────────────────────────────────────────────
# Module-level jitted training window with vmap-over-reps
#
# All "static" args here are Python objects whose identity is shared across
# instances of the same class with the same architecture and same n_reps.
# JIT cache hits as long as these stay the same and the input shapes match.
# ──────────────────────────────────────────────────

@functools.partial(
    jax.jit,
    static_argnames=(
        'loss_fn', 'recon_fn', 'opt_update',
        'encode', 'decode', 'latent_dim', 'extra', 'K_steps', 'PATIENCE',
    ),
)
def _jit_train_window_vmap(
    weights,             # rep-batched pytree, leaves shape (R, ...)
    opt_state,           # rep-batched pytree
    train_data,          # (N_train, D) — shared across reps
    test_data,           # (N_test, D)  — shared across reps
    val_data,            # (N_val, D)   — shared across reps
    w,                   # (n_hparams,) — shared across reps
    rng_init,            # (R, 2)        — per-rep RNG
    best_val_init,       # (R,)          — per-rep best test loss so far
    best_weights_init,   # rep-batched pytree
    best_epoch_init,     # (R,) int32    — per-rep epoch at which best loss was seen
    wait_init,           # (R,) int32    — per-rep patience counter
    done_init,           # (R,) bool     — per-rep done flag (frozen after patience)
    window_offset,       # scalar int32  — global epoch at start of this window
    loss_fn, recon_fn, opt_update, encode, decode,
    latent_dim, extra, K_steps, PATIENCE,
):
    """Run K_steps training steps for R reps in parallel, with per-rep
    early stopping via frozen state.

    Each rep tracks its own best-test-loss weights, best epoch index, and
    wait counter in the carry. Once a rep's wait exceeds PATIENCE, its
    `done` flag latches True and all subsequent step updates are masked
    via jnp.where to keep its state frozen.
    """

    def step_single_rep(carry, step_idx):
        """One training step for ONE rep. vmap is applied externally.
        step_idx is a scalar int32 (the step's position within this window)."""
        (weights, opt_state, rng, best_val, best_weights,
         best_epoch, wait, done) = carry

        # Compute the gradient step unconditionally (vmap can't skip work)
        rng, perm, sub = jax.random.split(rng, 3)
        fii = jax.random.permutation(perm, train_data.shape[0])
        grad_fn = jax.value_and_grad(
            lambda p: loss_fn(sub, p, train_data[fii,:], w, encode, decode, latent_dim, extra)
        )
        train_loss, grads = grad_fn(weights)
        updates, candidate_opt_state = opt_update(grads, opt_state, weights)
        candidate_weights = optax.apply_updates(weights, updates)

        # If done, freeze weights + opt_state (don't apply the update)
        new_weights = jax.tree_util.tree_map(
            lambda cand, old: jnp.where(done, old, cand),
            candidate_weights, weights,
        )
        new_opt_state = jax.tree_util.tree_map(
            lambda cand, old: jnp.where(done, old, cand),
            candidate_opt_state, opt_state,
        )

        # Eval reconstruction loss on the (possibly frozen) new weights
        test_loss = recon_fn(new_weights, test_data, encode, decode, latent_dim)
        # the reconstruction loss on val_data is not computed (returned as zeros)
        val_loss = jnp.zeros((), test_loss.dtype)

        # Best-weights tracking: only update if we improved AND not yet done
        improved = test_loss < best_val
        is_better = jnp.logical_and(improved, jnp.logical_not(done))
        new_best_val = jnp.where(is_better, test_loss, best_val)
        new_best_weights = jax.tree_util.tree_map(
            lambda nw, bw: jnp.where(is_better, nw, bw),
            new_weights, best_weights,
        )
        # Global epoch for this step (within the full training run)
        global_epoch = window_offset + step_idx
        new_best_epoch = jnp.where(is_better, global_epoch, best_epoch)

        # Patience counter: reset on improvement, increment otherwise, freeze if done
        new_wait = jnp.where(
            done,
            wait,
            jnp.where(improved, jnp.int32(0), wait + jnp.int32(1)),
        )
        # Latch done to True once wait >= PATIENCE (and keep True thereafter)
        new_done = jnp.logical_or(done, new_wait >= jnp.int32(PATIENCE))

        new_carry = (new_weights, new_opt_state, rng, new_best_val,
                     new_best_weights, new_best_epoch, new_wait, new_done)
        return new_carry, (train_loss, test_loss, val_loss, done)

    # Vmap over the rep dimension. The second arg (step_idx from xs) is
    # a scalar broadcast across reps.
    step_vmapped = jax.vmap(step_single_rep, in_axes=(0, None))

    init_carry = (weights, opt_state, rng_init, best_val_init, best_weights_init,
                  best_epoch_init, wait_init, done_init)
    step_indices = jnp.arange(K_steps, dtype=jnp.int32)
    final_carry, (train_losses, test_losses, val_losses, done_hist) = jax.lax.scan(
        step_vmapped, init_carry, xs=step_indices,
    )
    (final_weights, final_opt_state, final_rng,
     best_val, best_weights, best_epoch, final_wait, final_done) = final_carry
    # losses have shape (K_steps, R); done_hist has shape (K_steps, R)
    return (final_weights, final_opt_state, final_rng,
            best_val, best_weights, best_epoch, final_wait, final_done,
            train_losses, test_losses, val_losses, done_hist)


@functools.partial(
    jax.jit,
    static_argnames=('embed_fn', 'encode', 'latent_dim'),
)
def _jit_get_embedding_vmap(weights_batched, data, embed_fn, encode, latent_dim):
    """Compute embeddings for R reps in parallel.
    weights_batched: rep-batched pytree (each leaf has axis 0 of size R)
    data: (N, D), shared across reps
    Returns: (R, N, latent_dim)
    """
    embed_one = lambda w: embed_fn(w, data, encode, latent_dim)
    return jax.vmap(embed_one)(weights_batched)


# ──────────────────────────────────────────────────
# Base class
# ──────────────────────────────────────────────────

class AE_base:
    """Base autoencoder with vmap-over-reps + scan-over-epochs.

    train() runs `n_reps` independent reps simultaneously and returns an
    embedding of shape (R, N, latent_dim).

    Subclasses override:
      - encoder_output_dim() if encoder produces something other than latent_dim
      - _extra_static() to return a hashable tuple of any extra static args
      - the @staticmethod loss_fn / recon_fn / embed_fn
    """

    def __init__(self, encoder_widths, decoder_widths, input_dim, latent_dim,
                 rng_seed, n_reps=10, vmap_reps=None, hparams=(1.0,),
                 fname='default', f_act=stax.Relu, lr=1e-4,
                 save_models=True, K_steps=100, PATIENCE=2000, sub_idx=(),
                 save_dir="models"):
        """n_reps    = total replicates to produce (statistical reps)
        vmap_reps    = how many reps to vmap in parallel per chunk. Defaults
                       to n_reps (one chunk, all reps in parallel). Set to a
                       smaller value for memory-heavy methods — n_reps reps
                       will then be produced in ceil(n_reps/vmap_reps)
                       sequential chunks. Prefer values that divide n_reps
                       evenly to avoid a recompile on the smaller final chunk.
        """
        # Master RNG → split into n_reps independent rep keys
        self.rng_seed = rng_seed
        self.n_reps = int(n_reps)
        self.vmap_reps = int(vmap_reps) if vmap_reps is not None else self.n_reps
        if self.vmap_reps > self.n_reps:
            self.vmap_reps = self.n_reps
        if self.n_reps % self.vmap_reps != 0:
            import warnings
            warnings.warn(
                f"n_reps ({self.n_reps}) is not divisible by vmap_reps "
                f"({self.vmap_reps}) — the final chunk will have a smaller "
                f"batch size and trigger an additional JIT recompile.",
                RuntimeWarning,
            )
        master_key = jax.random.PRNGKey(rng_seed)
        rep_master_keys = jax.random.split(master_key, self.n_reps)  # (n_reps, 2)

        # State
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.eps = 1e-8
        self.hparams = hparams
        self.encoder_widths = tuple(encoder_widths)
        self.decoder_widths = tuple(decoder_widths)
        self.fname = fname
        self.f_act = f_act
        self.save_models = save_models
        self.K_steps = int(K_steps)
        self.PATIENCE = int(PATIENCE)
        self.sub_idx = sub_idx
        self.save_dir = save_dir

        # Build (or fetch from cache) the encoder/decoder apply functions
        enc_out_dim = self.encoder_output_dim()
        self.encoder_init, self.encode = _build_or_get_dense(
            self.encoder_widths, enc_out_dim, self.f_act)
        self.decoder_init, self.decode = _build_or_get_dense(
            self.decoder_widths, self.input_dim, self.f_act)

        # Build (or fetch) optimizer
        opt = _build_or_get_optimizer(lr)
        self.opt_init, self.opt_update = opt

        # Initialize R independent sets of weights via vmap over rep keys
        encoder_init = self.encoder_init
        decoder_init = self.decoder_init
        opt_init = self.opt_init
        in_dim = input_dim
        lat_dim = latent_dim

        def init_one_rep(rep_key):
            init_key, train_key = jax.random.split(rep_key)
            enc_key, dec_key = jax.random.split(init_key)
            _, enc_params = encoder_init(enc_key, (-1, in_dim))
            _, dec_params = decoder_init(dec_key, (-1, lat_dim))
            return (enc_params, dec_params), train_key

        # Vmap to get rep-batched weights and per-rep training RNG
        (self.weights, self.train_rngs) = jax.vmap(init_one_rep)(rep_master_keys)

        # Initialize optimizer state per rep
        self.opt_state = jax.vmap(opt_init)(self.weights)

        # Per-rep RNG for the train/val split (one key per rep, derived from master)
        self.split_rngs = jax.random.split(
            jax.random.fold_in(master_key, 12345), self.n_reps)

    # ──────────────────────────────────────────────────
    # Subclass hooks (architectural)
    # ──────────────────────────────────────────────────

    def encoder_output_dim(self):
        """Override to change encoder output dim (e.g. VAE returns 2*latent_dim)."""
        return self.latent_dim

    def _extra_static(self):
        """Override to return a hashable tuple of subclass-specific static args
        passed to the loss function (e.g. ('intrinsic', 64) for curvature AEs)."""
        return ()

    # ──────────────────────────────────────────────────
    # Subclass hooks (loss / eval / embedding)
    # @staticmethods so all instances of the same class share Python identity
    # ──────────────────────────────────────────────────

    @staticmethod
    def loss_fn(rng, params, batch, w, encode, decode, latent_dim, extra):
        """Default training loss = pure reconstruction (MSE summed over features)."""
        enc_params, dec_params = params
        z = encode(enc_params, batch)
        recon = decode(dec_params, z)
        return jnp.mean(jnp.sum(jnp.power(recon - batch, 2), axis=1))

    @staticmethod
    def recon_fn(weights, data, encode, decode, latent_dim):
        """Validation reconstruction loss (deterministic, used for early stopping)."""
        z = encode(weights[0], data)
        recon = decode(weights[1], z)
        return jnp.mean(jnp.sum(jnp.power(recon - data, 2), axis=1))

    @staticmethod
    def embed_fn(weights, data, encode, latent_dim):
        """Extract latent embedding from data."""
        return encode(weights[0], data)

    # ──────────────────────────────────────────────────
    # Vmapped + windowed training loop
    # ──────────────────────────────────────────────────

    @staticmethod
    def _format_eta(seconds):
        """Format a duration in seconds as H:MM:SS (or M:SS if under 1 h)."""
        if seconds is None or not np.isfinite(seconds) or seconds < 0:
            return "     ?"
        seconds = int(round(seconds))
        if seconds >= 3600:
            h = seconds // 3600
            m = (seconds % 3600) // 60
            s = seconds % 60
            return f"{h:d}:{m:02d}:{s:02d}"
        else:
            m = seconds // 60
            s = seconds % 60
            return f"  {m:2d}:{s:02d}"

    @staticmethod
    def _render_progress_bars(best_epoch_np, done_np, current_epoch,
                              max_epochs, patience, bar_width=100,
                              seconds_per_epoch=None):
        """Return a list of strings (one per rep), each a progress bar.

        Active reps show a bar filled to `current_epoch / max_epochs` with a
        '[best@N]' label and an ETA (estimated from the running average wall
        time per epoch). Stopped reps show a bar filled to their stopping
        epoch (best_epoch + patience) with a '[done@N]' label and ETA 0:00.
        """
        lines = []
        R = len(best_epoch_np)
        for r in range(R):
            be = int(best_epoch_np[r])
            if done_np[r]:
                # Exact stop epoch = best_epoch + patience (when wait crossed threshold)
                if be < 0:
                    stop_epoch = min(patience, max_epochs)
                else:
                    stop_epoch = min(be + patience, max_epochs)
                frac = stop_epoch / max_epochs
                filled = int(round(frac * bar_width))
                bar = "#" * filled + "." * (bar_width - filled)
                status = f"done@{be:>6d}"
                eta_str = "   0:00"
            else:
                frac = min(current_epoch / max_epochs, 1.0)
                filled = int(round(frac * bar_width))
                bar = "#" * filled + "." * (bar_width - filled)
                if be < 0:
                    status = f"training      "
                else:
                    status = f"best@{be:>6d}"
                if seconds_per_epoch is not None and seconds_per_epoch > 0:
                    remaining_epochs = max(0, max_epochs - current_epoch)
                    eta_str = AE_base._format_eta(
                        remaining_epochs * seconds_per_epoch)
                else:
                    eta_str = "     ?"
            lines.append(
                f"  rep {r:2d}: [{bar}] {frac*100:5.1f}% {status}  ETA {eta_str}"
            )
        return lines

    def train(self, data, ind_train, ind_val, val_frac, num_epochs,
              verbose=False, show_progress=False,ttype='none'):
        """Train n_reps replicates and return embeddings of shape (n_reps, N, latent_dim).

        Replicates are processed in chunks of size self.vmap_reps. Each chunk
        trains vmap_reps reps simultaneously via vmap; chunks run sequentially.
        This lets memory-heavy methods produce all n_reps statistical replicates
        while capping peak GPU memory at vmap_reps worth of activations.

        Each rep has its own early-stopping wait counter. Once a rep's wait
        exceeds self.PATIENCE, it latches into a "done" state and its weights
        stop updating. The outer window loop within a chunk breaks once every
        rep in that chunk is done.

        ind_train:  indices into `data` to use for training
        ind_val:    indices into `data` of the OOD points (passed to the training
                    step as val_data; their loss is not computed)
        val_frac:   fraction of ind_train held out as test set (for early stopping)
        num_epochs: maximum training epochs per rep (rounded up to a multiple of K_steps)
        """
        loss_fn = type(self).loss_fn
        recon_fn = type(self).recon_fn
        embed_fn = type(self).embed_fn
        encode = self.encode
        decode = self.decode
        opt_update = self.opt_update
        latent_dim = self.latent_dim
        extra = self._extra_static()
        K_steps = self.K_steps
        PATIENCE = self.PATIENCE
        n_reps = self.n_reps
        vmap_reps = self.vmap_reps
        n_chunks = (n_reps + vmap_reps - 1) // vmap_reps

        # Prepare data (shared across all chunks and reps)
        ind_train_np = np.asarray(ind_train)
        fii = np.asarray(jax.random.permutation(self.split_rngs[0], ind_train_np))
        n_test = max(1, int(len(ind_train_np) * val_frac))
        ind_train_inner = fii[n_test:]
        ind_test = fii[:n_test]

        train_data = jax.device_put(data[ind_train_inner, :])
        test_data = jax.device_put(data[ind_test, :])
        val_data = jax.device_put(data[np.asarray(ind_val), :])
        full_data = jax.device_put(data)

        # hparams as JAX array (traced, shared across reps)
        w = jnp.asarray(self.hparams, dtype=jnp.float32)

        # File handling
        folder_name = None
        if self.save_models:
            folder_name = os.path.join(self.save_dir, self.fname + "_" + ttype + "_" + str(self.latent_dim) + "D")
            for i in range(len(self.hparams)):
                folder_name += "_" + str(self.hparams[i])

        num_windows = (num_epochs + K_steps - 1) // K_steps

        # Accumulators across chunks
        chunk_embs = []                 # list of (R_chunk, N, latent_dim) arrays
        chunk_weights = []              # per-chunk best weights (host copies)
        all_best_val = np.empty(n_reps, dtype=np.float32)
        all_best_epoch = np.full(n_reps, -1, dtype=np.int32)
        all_done = np.zeros(n_reps, dtype=bool)
        total_windows_run = 0
        total_epochs_run = 0

        tic = time.time()

        for chunk_idx in range(n_chunks):
            start = chunk_idx * vmap_reps
            end = min(start + vmap_reps, n_reps)
            R_chunk = end - start

            # Slice pre-created rep-batched state for this chunk
            weights = jax.tree_util.tree_map(
                lambda x: x[start:end], self.weights)
            opt_state = jax.tree_util.tree_map(
                lambda x: x[start:end], self.opt_state)
            rng = self.train_rngs[start:end]

            # Multi-GPU: shard the replicate axis across devices. Replicates
            # are independent, so this changes nothing but where they run.
            # If R_chunk is not a multiple of the device count, pad with
            # copies of the chunk's first replicate (results discarded).
            n_dev = len(jax.devices()) if getattr(self, "multi_gpu", True) else 1
            n_dev = min(n_dev, R_chunk)
            R_pad = -(-R_chunk // n_dev) * n_dev
            if R_pad > R_chunk:
                pad = lambda x: jnp.concatenate([x, jnp.repeat(x[:1], R_pad - R_chunk, axis=0)], axis=0)
                weights = jax.tree_util.tree_map(pad, weights)
                opt_state = jax.tree_util.tree_map(pad, opt_state)
                rng = pad(rng)

            # Fresh per-chunk best/wait/done state
            best_val = jnp.full((R_pad,), jnp.inf, dtype=jnp.float32)
            best_weights = weights
            best_epoch = jnp.full((R_pad,), -1, dtype=jnp.int32)
            wait = jnp.zeros((R_pad,), dtype=jnp.int32)
            done = jnp.zeros((R_pad,), dtype=jnp.bool_)
            if n_dev > 1:
                from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS
                mesh = Mesh(np.array(jax.devices()[:n_dev]), ("r",))
                shard = lambda x: jax.device_put(x, NamedSharding(mesh, PS("r")))
                (weights, opt_state, rng, best_val, best_weights, best_epoch, wait, done) = \
                    jax.tree_util.tree_map(shard, (weights, opt_state, rng, best_val,
                                                   best_weights, best_epoch, wait, done))
                rep = lambda x: jax.device_put(x, NamedSharding(mesh, PS()))
                train_data_c, test_data_c, val_data_c, full_data_c = map(
                    rep, (train_data, test_data, val_data, full_data))
            else:
                train_data_c, test_data_c, val_data_c, full_data_c = train_data, test_data, val_data, full_data

            chunk_stopped_early = False
            windows_run = 0
            first_progress_draw = True
            # Wall-time tracking for ETA. We start the timer at the END of
            # window 0 so that the JIT compile (paid in window 0) doesn't
            # skew the running-average seconds-per-epoch estimate.
            timer_start = None
            seconds_per_epoch = None

            if show_progress:
                # Print a chunk header above the progress block
                print(f"  chunk {chunk_idx+1}/{n_chunks} "
                      f"(reps {start}-{end-1}):", flush=True)

            for window in range(num_windows):
                window_offset = jnp.int32(window * K_steps)
                (weights, opt_state, rng,
                 best_val, best_weights, best_epoch, wait, done,
                 _win_tr, _win_te, _win_va, _win_done) = _jit_train_window_vmap(
                    weights, opt_state, train_data_c, test_data_c, val_data_c, w, rng,
                    best_val, best_weights, best_epoch, wait, done, window_offset,
                    loss_fn=loss_fn, recon_fn=recon_fn, opt_update=opt_update,
                    encode=encode, decode=decode,
                    latent_dim=latent_dim, extra=extra,
                    K_steps=K_steps, PATIENCE=PATIENCE,
                )
                windows_run += 1

                # One sync per window: materialize done + best_epoch on CPU.
                # We reuse these values for the progress bar and the all-done
                # check so we only pay the sync once.
                done_np = np.asarray(done)[:R_chunk]
                best_epoch_np = np.asarray(best_epoch)[:R_chunk]

                # ETA timing: start the clock after window 0 finishes
                # (so we exclude the JIT compile), then update the running
                # seconds-per-epoch average each subsequent window.
                now = time.time()
                if window == 0:
                    timer_start = now
                else:
                    elapsed = now - timer_start
                    epochs_measured = window * K_steps  # windows 1..window
                    if epochs_measured > 0:
                        seconds_per_epoch = elapsed / epochs_measured

                if show_progress:
                    current_epoch = (window + 1) * K_steps
                    bar_lines = self._render_progress_bars(
                        best_epoch_np, done_np, current_epoch,
                        num_epochs, PATIENCE, bar_width=100,
                        seconds_per_epoch=seconds_per_epoch,
                    )
                    if not first_progress_draw:
                        # Move cursor up R_chunk lines to overwrite
                        print(f"\033[{R_chunk}A", end="", flush=False)
                    for line in bar_lines:
                        # \033[K clears to end of line (prevents leftover chars)
                        print(f"\033[K{line}", flush=False)
                    # Final flush after all bar lines are drawn
                    import sys as _sys
                    _sys.stdout.flush()
                    first_progress_draw = False

                # Early-stop check uses the already-synced done_np
                if done_np.all():
                    chunk_stopped_early = True
                    break

            total_windows_run += windows_run
            total_epochs_run += windows_run * K_steps

            # Record per-rep stats for this chunk
            all_best_val[start:end] = np.asarray(best_val)[:R_chunk]
            all_best_epoch[start:end] = np.asarray(best_epoch)[:R_chunk]
            all_done[start:end] = np.asarray(done)[:R_chunk]

            # Compute embeddings for this chunk: (R_chunk, N, latent_dim)
            chunk_emb = _jit_get_embedding_vmap(
                best_weights, full_data_c,
                embed_fn=embed_fn, encode=encode, latent_dim=latent_dim,
            )
            chunk_embs.append(np.asarray(chunk_emb)[:R_chunk])
            chunk_weights.append(jax.tree_util.tree_map(lambda x: np.asarray(x)[:R_chunk], best_weights))

            if verbose:
                status = "[all-stopped]" if chunk_stopped_early else "[max-epochs]"
                be_np = np.asarray(best_epoch)
                print(f"  chunk {chunk_idx+1}/{n_chunks} (reps {start}-{end-1}): "
                      f"windows={windows_run}/{num_windows}  "
                      f"{status}  "
                      f"best_test=[{float(best_val.min()):.4f}, "
                      f"{float(best_val.max()):.4f}]  "
                      f"best_epoch=[{int(be_np.min())}, {int(be_np.max())}]")

        # Stack chunk embeddings along the rep axis → (n_reps, N, latent_dim)
        embs = np.concatenate(chunk_embs, axis=0)

        # Store per-rep stats on the instance so callers (e.g. the benchmark
        # loop) can access them after training.
        # best (early-stopping) weights of every replicate, leading axis = rep
        self.best_weights_ = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs, axis=0), *chunk_weights)
        self.best_val_per_rep = all_best_val
        self.best_epoch_per_rep = all_best_epoch
        self.done_per_rep = all_done

        if verbose:
            n_done_total = int(all_done.sum())
            print(f"  total: chunks={n_chunks}  vmap_reps={vmap_reps}  "
                  f"n_reps={n_reps}  reps_done={n_done_total}/{n_reps}  "
                  f"best_test_min={all_best_val.min():.4f}  "
                  f"max={all_best_val.max():.4f}  "
                  f"best_epoch_min={int(all_best_epoch.min())}  "
                  f"max={int(all_best_epoch.max())}  "
                  f"| {time.time() - tic:.2f}s")

        if self.save_models:
            # Note: per-chunk loss histories are not concatenated (they may
            # differ in length per chunk due to early stopping). Save just
            # the summary stats.
            summary = {
                'best_val_per_rep': all_best_val,
                'best_epoch_per_rep': all_best_epoch,
                'done_per_rep': all_done.astype(np.int32),
                'n_reps': self.n_reps,
                'vmap_reps': self.vmap_reps,
                'rseed': self.rng_seed,
                'I_train': np.asarray(ind_train_inner),
                'I_test': np.asarray(ind_test),
                'I_val': np.asarray(ind_val),
                'sub_idx': np.asarray(self.sub_idx)
            }
            
            enc_params, dec_params = best_weights
            enc_leaves = jax.tree_util.tree_leaves(enc_params)
            dec_leaves = jax.tree_util.tree_leaves(dec_params)
            # [:R_chunk] drops padding replicates added for multi-GPU sharding
            save_dict = {"encoder": {f"layer{i}": np.array(v)[:R_chunk] for i, v in enumerate(enc_leaves)},
                          "decoder": {f"layer{i}": np.array(v)[:R_chunk] for i, v in enumerate(dec_leaves)},
            }
            summary.update(save_dict)
            
            if not os.path.isdir(folder_name):
                os.makedirs(folder_name, exist_ok=True)
            io.savemat(folder_name + '/summary.mat', summary)

        return embs


# ──────────────────────────────────────────────────
# AE subclasses
# ──────────────────────────────────────────────────


class JaxVAE(AE_base):
    """Vanilla VAE: encoder outputs (mu, logvar), reparam trick, KL term.
    hparams = (beta,) — KL weight."""

    def encoder_output_dim(self):
        return 2 * self.latent_dim

    @staticmethod
    def loss_fn(rng, params, batch, w, encode, decode, latent_dim, extra):
        enc_params, dec_params = params
        beta = w[0]
        h = encode(enc_params, batch)
        mu = h[:, :latent_dim]
        logvar = h[:, latent_dim:]
        std = jnp.exp(0.5 * logvar)
        eps = jax.random.normal(rng, mu.shape)
        z = mu + std * eps
        recon = decode(dec_params, z)
        recon_loss = jnp.mean(jnp.sum(jnp.power(recon - batch, 2), axis=1))
        kl = -0.5 * jnp.mean(
            jnp.sum(1 + logvar - jnp.power(mu, 2) - jnp.exp(logvar), axis=1)
        )
        return recon_loss + beta * kl

    @staticmethod
    def recon_fn(weights, data, encode, decode, latent_dim):
        h = encode(weights[0], data)
        mu = h[:, :latent_dim]
        recon = decode(weights[1], mu)
        return jnp.mean(jnp.sum(jnp.power(recon - data, 2), axis=1))

    @staticmethod
    def embed_fn(weights, data, encode, latent_dim):
        h = encode(weights[0], data)
        return h[:, :latent_dim]


class JaxCurvatureAE(AE_base):
    """Min Curvature Autoencoder (Lee & Park, TAG-ML 2023).
    Deterministic encoder. Adds curvature regularization to the loss.

    curvature_type='intrinsic' = MICAE
    curvature_type='extrinsic' = MECAE

    hparams = (alpha,) — curvature weight.
    """

    def __init__(self, *args, curvature_type='intrinsic', n_curv=64, **kwargs):
        self.curvature_type = curvature_type
        self.n_curv = n_curv
        kwargs.setdefault('f_act', stax.Softplus)
        super().__init__(*args, **kwargs)

    def _extra_static(self):
        return (self.curvature_type, self.n_curv)

    @staticmethod
    def loss_fn(rng, params, batch, w, encode, decode, latent_dim, extra):
        enc_params, dec_params = params
        alpha = w[0]
        curvature_type, n_curv = extra

        z = encode(enc_params, batch)
        recon = decode(dec_params, z)
        recon_loss = jnp.mean(jnp.sum(jnp.power(recon - batch, 2), axis=1))

        # curvature regularization on the first n_curv points of the batch
        n = min(int(n_curv), int(batch.shape[0]))
        z_sub = z[:n]

        if curvature_type == 'extrinsic':
            curv = JaxCurvatureAE._extrinsic_curvature(decode, dec_params, z_sub, rng,
                                                       latent_dim)
        else:
            curv = JaxCurvatureAE._intrinsic_curvature(decode, dec_params, z_sub, rng,
                                                       latent_dim)

        return recon_loss + alpha * curv

    @staticmethod
    def _extrinsic_curvature(decode, dec_params, z, rng, latent_dim):
        """EC = 1/2 * E_v[ ||dTv/dz||^2 ] where Tv = J G^{-1} J^T v."""
        m = latent_dim
        decode_single = lambda z_single: decode(dec_params, z_single[None, :])[0]

        J = jax.vmap(jax.jacfwd(decode_single))(z)
        D = J.shape[1]
        Jt = jnp.transpose(J, (0, 2, 1))
        G = jnp.einsum('bij,bjk->bik', Jt, J)
        G_reg = G + 1e-6 * jnp.eye(m)
        eye = jnp.broadcast_to(jnp.eye(m), G_reg.shape)
        G_inv = jnp.linalg.solve(G_reg, eye)

        v = jax.random.normal(rng, (z.shape[0], D))

        def Tv_fn(z_):
            J_ = jax.vmap(jax.jacfwd(decode_single))(z_)
            J_t = jnp.transpose(J_, (0, 2, 1))
            G_ = jnp.einsum('bij,bjk->bik', J_t, J_)
            G_reg_ = G_ + 1e-6 * jnp.eye(m)
            eye_ = jnp.broadcast_to(jnp.eye(m), G_reg_.shape)
            G_inv_ = jnp.linalg.solve(G_reg_, eye_)
            JTv = jnp.einsum('bij,bj->bi', J_t, v)
            GiJTv = jnp.einsum('bij,bj->bi', G_inv_, JTv)
            Tv = jnp.einsum('bij,bj->bi', J_, GiJTv)
            return Tv

        eye_m = jnp.eye(m)
        def jvp_along(tangent_dir):
            tangent = jnp.broadcast_to(tangent_dir, (z.shape[0], m))
            _, dTv_i = jax.jvp(Tv_fn, (z,), (tangent,))
            return dTv_i
        dTv = jax.vmap(jvp_along)(eye_m)
        dTv = jnp.transpose(dTv, (1, 2, 0))  # (batch, D, m)

        dTvT_dTv = jnp.einsum('bij,bik->bjk', dTv, dTv)
        ec = 0.5 * jnp.sum(dTvT_dTv * G_inv, axis=(1, 2))
        return ec.mean()

    @staticmethod
    def _intrinsic_curvature(decode, dec_params, z, rng, latent_dim):
        """Approximate intrinsic curvature via Hutchinson + JVP."""
        m = latent_dim
        rng_v, rng_w = jax.random.split(rng)
        v = jax.random.normal(rng_v, (z.shape[0], m))
        w_rand = jax.random.normal(rng_w, (z.shape[0], m))

        decode_single = lambda z_single: decode(dec_params, z_single[None, :])[0]

        J = jax.vmap(jax.jacfwd(decode_single))(z)
        Jt = jnp.transpose(J, (0, 2, 1))
        G = jnp.einsum('bij,bjk->bik', Jt, J)
        G_reg = G + 1e-6 * jnp.eye(m)

        def Gv_fn(z_):
            J_ = jax.vmap(jax.jacfwd(decode_single))(z_)
            J_t = jnp.transpose(J_, (0, 2, 1))
            G_ = jnp.einsum('bij,bjk->bik', J_t, J_)
            return jnp.einsum('bij,bj->bi', G_, v)

        _, vgradGv = jax.jvp(Gv_fn, (z,), (v,))

        Ginv_vgGv = jnp.linalg.solve(G_reg, vgradGv[..., None]).squeeze(-1)
        Ginv2_vgGv = jnp.linalg.solve(G_reg, Ginv_vgGv[..., None]).squeeze(-1)

        ic = 0.5 * jnp.power(jnp.sum(w_rand * Ginv2_vgGv, axis=1), 2)
        return ic.mean()
