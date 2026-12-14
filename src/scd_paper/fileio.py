"""Write the benchmark embedding files of every benchmark runner: ``<stem>.json``
(per-replicate metrics) and ``<stem>.mat`` (embeddings, labels and splits), read by
:mod:`scd_paper.merge` and :mod:`scd_paper.analyze`."""
import json

import numpy as np
import scipy.io as sio


def save_embeddings(stem, results, embeddings, method_names, splits, L_day, L_type, NC, n_reps):
    """Write ``stem.json`` and ``stem.mat``.

    stem.json: ``results``, ``{method: {split: [metrics of each replicate]}}``.
    stem.mat: ``method_names``, ``split_names``, ``n_components``, ``n_reps`` and, for
    each method m (with "-" and " " replaced by "_"): ``L_day_<m>``, ``L_type_<m>``,
    ``train_idx_<m>_<split>``, ``ood_idx_<m>_<split>``, and for each replicate r
    ``emb_all_<m>_<split>_rep<r>`` (model trained on all points) and
    ``emb_split_<m>_<split>_rep<r>`` (model trained on the split's training points).
    """
    with open(stem + ".json", "w") as f:
        json.dump(results, f, indent=2)
    split_names = list(splits.keys())
    mat_out = {"method_names": np.array(method_names, dtype=object),
               "split_names": np.array(split_names, dtype=object),
               "n_components": NC, "n_reps": n_reps}
    n_saved = 0
    for mname in method_names:
        safe = mname.replace("-", "_").replace(" ", "_")
        mat_out[f"L_day_{safe}"] = L_day
        mat_out[f"L_type_{safe}"] = L_type
        for sname in split_names:
            tr, od = splits[sname]
            mat_out[f"train_idx_{safe}_{sname}"] = tr
            mat_out[f"ood_idx_{safe}_{sname}"] = od
            for r, emb in enumerate(embeddings[mname][sname]):
                if emb is not None:
                    mat_out[f"emb_all_{safe}_{sname}_rep{r}"] = emb["emb_all"]
                    mat_out[f"emb_split_{safe}_{sname}_rep{r}"] = emb["emb_split"]
                    n_saved += 1
    sio.savemat(stem + ".mat", mat_out)
    print(f"Saved {stem}.json/.mat ({n_saved} embeddings)", flush=True)
