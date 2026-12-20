# STMLS inputs and predictions

Prepare one `SliceData` per measured section or slab. Register the sections
in a common XYZ coordinate system, using the same units on all three axes.
A row represents one cell or spot. Keep the same row order across expression,
coordinates, annotations and cell or spot IDs.

## Read an AnnData object

Use an AnnData object for one section. STMLS reads expression from `X`,
gene names from `var_names`, observation IDs from `obs_names` and the
specified coordinate and annotation fields.

```python
from stmls import SliceData

section = SliceData.from_anndata(
    adata,
    source_id="known_1",
    coordinate_key="spatial3d",  # adata.obsm["spatial3d"] has three columns
    label_key="cell_type",       # adata.obs["cell_type"] contains the labels
)
```

The [tutorial notebooks](https://github.com/Ch1n-X1/STMLS_tutorial/tree/main/notebooks)
show how to split a single AnnData object into sections.

## Prepare folders for the command line

The [command-line examples](runtime.md#command-line-workflow) read two files
per section. To export the `section` above, run this from the STMLS repository root.

```python
from pathlib import Path

import numpy as np
from scipy import sparse

folder = Path("../prepared") / section.source_id
folder.mkdir(parents=True, exist_ok=True)
sparse.save_npz(folder / "expression.npz", section.expression)
np.savez_compressed(
    folder / "metadata.npz",
    coords=section.coords,
    labels=section.labels,
    genes=section.gene_names,
    cell_id=section.cell_ids,
    source_id=np.asarray(section.source_id, dtype="U"),
)

loaded = SliceData.from_folder(folder)
```

| File or field | Contents |
| --- | --- |
| `expression.npz` | SciPy sparse matrix of observations × genes, converted to CSR float32 |
| `coords` | Finite numeric array of shape (observations, 3) in X, Y, Z order |
| `labels` | One cell type or tissue label per observation |
| `genes` or `gene_names` | Unique gene names in matrix column order |
| `cell_id` or `cell_ids` | Unique observation IDs within this section |
| `source_id` | Unique section ID, defaulting to the folder name |

Store the metadata fields in `metadata.npz` and use NumPy Unicode arrays
for strings. STMLS loads metadata with `allow_pickle=False`. Keep section
and observation IDs stable because they determine the cross-validation sample.

## Expression and depth

Supply finite, nonnegative expression values on a common scale. For example,
to use logCP10K, normalize counts to 10,000 per observation, apply `log1p`
and select the shared genes. Place the genes in the same order in every input.
For fold-specific panels, see [cross-validation](cross_validation.md#gene-panels-and-custom-folds).
STMLS fits its expression representations on each input pair.

Keep the measured Z coordinate of each observation. A section's
`reference_mean_z` defaults to its mean Z. When loading a subset, you can pass
the mean depth of the full section to `SliceData.from_anndata`.

A `Query` specifies the number of cells or spots to generate and a depth.
Use `target_z` for a depth in the input coordinate system or `t` for the
fraction of the interval from the left section to the right. For distinct
mean depths, `t = (target_z - mean_z_left) / (mean_z_right - mean_z_left)`.
Choose a value from 0 to 1.

```python
from stmls import Query

midpoint = Query(n_points=5000, t=0.5, query_id="middle")
```

Set `MethodConfig(planar=True)` for a flat section at the requested depth.
For a slab with varying depths, use `planar=False`. Choose the same task
settings for cross-validation and reconstruction.

## Read a prediction

`result.arrays` contains the following reconstruction outputs.

| Key | Contents |
| --- | --- |
| `coords_pred` | Predicted XYZ positions in the input coordinate system |
| `expression_pred` | Predicted expression, with columns in `gene_names` order |
| `probability` | Cell-type or tissue-label probabilities in `label_names` order |
| `hard_label_id` | Index of the most probable label for each prediction |

```python
arrays = result.arrays
labels = arrays["label_names"][arrays["hard_label_id"]]
result.save("../predictions/middle.npz")
```

Choose a new file name for each saved result. The companion
`middle.audit.json` records the query, method settings and timing.
For batch output locations, see the [runtime guide](runtime.md).
