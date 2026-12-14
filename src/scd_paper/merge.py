"""
scd_paper.merge -- combine benchmark embedding files (JSON + .mat pairs, see
:mod:`scd_paper.fileio`) into one pair.

Files are merged in the order given: for a method in several files, the later
file's results replace the earlier ones. Each .json must have its .mat next
to it (same name).

Usage:
    python -m scd_paper.merge file1.json file2.json [file3.json ...] [-o output_prefix]

writes {output_prefix}.json and {output_prefix}.mat.
"""

import argparse
import json
import numpy as np
import scipy.io as sio
import os


def _extract(arr):
    """Unwrap scipy.io nested string arrays."""
    out = []
    for s in arr.ravel():
        while hasattr(s, 'ravel') and s.ndim > 0:
            s = s.ravel()[0]
        out.append(str(s).strip())
    return out


def merge_json_pair(acc, new):
    """Merge a new JSON dict into the accumulator. New overwrites acc."""
    overlap = set(acc.keys()) & set(new.keys())
    if overlap:
        print(f"  Overlap in JSON ({len(overlap)} methods): new file overwrites")
    acc.update(new)
    return acc


def merge_mat_pair(acc, new):
    """Merge a new MAT dict into the accumulator. New overwrites acc.

    Format (written by scd_paper.fileio.save_embeddings):
      method_names, split_names, n_components, n_reps
      L_day_{safe_method}, L_type_{safe_method}
      train_idx_{safe_method}_{split}, ood_idx_{safe_method}_{split}
      emb_all_{safe_method}_{split}_rep{r}, emb_split_{safe_method}_{split}_rep{r}

    Each method carries its own metadata, so files generated from different
    underlying datasets can be merged without restriction.
    """
    names_acc = _extract(acc['method_names'])
    names_new = _extract(new['method_names'])
    splits_acc = _extract(acc['split_names'])
    splits_new = _extract(new['split_names'])

    assert splits_acc == splits_new, f"Split names differ: {splits_acc} vs {splits_new}"

    overlap = set(names_acc) & set(names_new)
    if overlap:
        print(f"  Overlap in MAT ({len(overlap)} methods): new file overwrites")

    # Combined method names: keep order of acc (minus overlap), then new
    names_acc_kept = [n for n in names_acc if n not in overlap]
    combined_names = names_acc_kept + names_new

    merged = {}
    merged['method_names'] = np.array(combined_names, dtype=object)
    merged['split_names'] = np.array(splits_acc, dtype=object)
    for key in ('n_components', 'n_reps'):
        if key in acc:
            merged[key] = acc[key]
        elif key in new:
            merged[key] = new[key]

    # All other keys are per-method (L_day_*, L_type_*, train_idx_*, ood_idx_*,
    # emb_all_*, emb_split_*). Each starts with one of these prefixes followed
    # by the safe method name. Drop overlapping methods from acc, then take
    # everything from new.
    PER_METHOD_PREFIXES = ('L_day_', 'L_type_', 'train_idx_', 'ood_idx_',
                            'emb_all_', 'emb_split_')
    overlap_safe = {n.replace('-', '_').replace(' ', '_') for n in overlap}

    def _belongs_to_overlap(key):
        for prefix in PER_METHOD_PREFIXES:
            if key.startswith(prefix):
                rest = key[len(prefix):]
                for safe_name in overlap_safe:
                    if rest == safe_name or rest.startswith(safe_name + '_'):
                        return True
                return False
        return False

    def _is_per_method(key):
        return any(key.startswith(p) for p in PER_METHOD_PREFIXES)

    for key in acc:
        if _is_per_method(key) and not _belongs_to_overlap(key):
            merged[key] = acc[key]
    for key in new:
        if _is_per_method(key):
            merged[key] = new[key]

    return merged


def main():
    parser = argparse.ArgumentParser(
        description='Merge N benchmark file pairs (later files overwrite earlier ones)')
    parser.add_argument('inputs', nargs='+',
                        help='Input JSON files (>=2). Each must have a matching .mat file.')
    parser.add_argument('-o', '--output', default='benchmark_embeddings_merged',
                        help='Output prefix (default: benchmark_embeddings_merged)')
    args = parser.parse_args()

    if len(args.inputs) < 2:
        parser.error('Need at least 2 input files to merge.')

    json_paths = args.inputs
    mat_paths = [p.replace('.json', '.mat') for p in json_paths]
    out_json = args.output + '.json'
    out_mat = args.output + '.mat'

    # -- JSON merge ---------------------------------------------------------
    print(f"\nMerging {len(json_paths)} JSON files ...")
    j_merged = {}
    for i, p in enumerate(json_paths):
        print(f"  [{i+1}/{len(json_paths)}] {p}")
        with open(p) as f:
            j_new = json.load(f)
        print(f"    {len(j_new)} methods")
        j_merged = merge_json_pair(j_merged, j_new)
    print(f"  Final: {len(j_merged)} methods")

    with open(out_json, 'w') as f:
        json.dump(j_merged, f, indent=2)
    print(f"  Saved -> {out_json}")

    # -- MAT merge ----------------------------------------------------------
    existing_mats = [p for p in mat_paths if os.path.exists(p)]
    missing_mats = [p for p in mat_paths if not os.path.exists(p)]
    if missing_mats:
        print(f"\nWARNING: missing .mat files: {missing_mats}")

    if len(existing_mats) >= 2:
        print(f"\nMerging {len(existing_mats)} MAT files ...")
        m_merged = None
        for i, p in enumerate(existing_mats):
            print(f"  [{i+1}/{len(existing_mats)}] {p}")
            m = sio.loadmat(p, simplify_cells=False)
            m = {k: v for k, v in m.items() if not k.startswith('__')}
            n_methods = len(_extract(m['method_names']))
            n_emb = sum(1 for k in m if k.startswith('emb_all_'))
            print(f"    {n_methods} methods, {n_emb} embeddings")
            if m_merged is None:
                m_merged = m
            else:
                m_merged = merge_mat_pair(m_merged, m)

        sio.savemat(out_mat, m_merged, do_compression=True)
        print(f"  Saved -> {out_mat}")
    else:
        print(f"\nSkipping MAT merge (need >=2 .mat files).")

    # -- Summary ------------------------------------------------------------
    print(f"\nDone. Merged results:")
    print(f"  JSON: {out_json}  ({len(j_merged)} methods)")
    if os.path.exists(out_mat):
        check = sio.loadmat(out_mat)
        n_methods = check['method_names'].ravel().shape[0]
        n_emb_keys = sum(1 for k in check if k.startswith('emb_all_'))
        print(f"  MAT:  {out_mat}  ({n_methods} methods, {n_emb_keys} embedding arrays)")


if __name__ == '__main__':
    main()
