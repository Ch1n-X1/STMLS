# Cross-validation

Use at least three registered sections with the same gene panel. By default,
STMLS sorts the sections by mean depth. For each consecutive triple, it
reconstructs the middle section from its two neighbors. All folds contribute
equally to the choice of one configuration for the group.

```python
import stmls

task = stmls.MethodConfig(planar=True)
report = stmls.cross_validate(sections, config=task, status=stmls.show_progress)
method = stmls.MethodConfig.from_candidate(report["top1"], task)
```

Use `method` for reconstruction. Passing the same `task` to both calls
preserves the expression dimensions and depth settings.

## How STMLS selects parameters

1. **Screen four geometries.** Combine `eta_0` (0.25 or 0.50) with `gamma`
   (0.50 or 0.75). The grid fixes `d_g=50`, `k_context=20`, `omega_c=0.7`,
   `k_m=36` and `k_retrieval=32`.
2. **Retain up to two geometries.** Rank by the mean percentile rank of
   normalized CD, HD95, HD and depth Wasserstein distance. Omit the depth
   term when every validation section has constant depth. Relative to the
   leader, CD and HD95 may increase by at most 10%, HD and depth error by
   at most 25%.
3. **Combine expression and label weights.** Both weights range from 0 to 1.
   The grid uses steps of 0.25 for `alpha` and 0.125 for `pi`. Expression
   scores depend on `alpha` and label scores on `pi`, so nine paired
   evaluations per geometry provide scores for all 45 combinations.
4. **Rank and refine.** The reference maximizes the mean normalized gene
   and cell Pearson correlations. Alternatives must meet classification
   thresholds, limit correlation loss to 10% and reduce both spatial
   autocorrelation errors by at least twice that loss. Refine `alpha` by
   ±0.125 around the leader and a distinct backup, combine each new value
   with all nine `pi` values and rerank the expanded grid.
5. **Validate distinct finalists.** If the leader and correlation reference
   differ, evaluate both again on complete folds and rerank them. Otherwise
   use their common configuration.

The backup differs in geometry or `alpha`. If no other eligible candidate
qualifies, STMLS first considers candidates that pass the geometry and
classification checks, then any distinct candidate. The
[selection rules](../src/stmls/cv/policy.py) define the thresholds and tie
breaks. Use `report["top1"]` for prediction. `report["top2"]` records the
backup, which may fall outside the selection thresholds.

The screening sample contains up to 2,048 observations per flanking section
and 1,024 in the middle section. Stable identifiers determine the sample.
Relative depth and the counts used for allocation come from the complete
sections. The sampled validation count sets the requested output size and
the sampled training counts bound the feasible allocation.

## Task settings

Set `planar=True` to generate a section at a fixed depth. For a slab, use
`planar=False` and retain the measured depth of each input point. Set
`depth_refinement=True` to adjust predicted depths using the local surface.
Use the same task configuration for validation and prediction.

`matching_dims` controls nearest-neighbor matching for expression and labels.
Choose 2 for XY or 3 for XYZ. The spatial graph uses the same dimensions
unless you pass `graph_dims` separately. Geometry scores always use XYZ.

## Gene panels and custom folds

By default, STMLS uses the supplied gene panel in every fold.
When selecting genes separately for each fold, use only its two training
sections. Pass `fold_genes={fold_id: ordered_gene_names, ...}` to align
the sampled matrices by gene name.

To validate selected section triples, pass a list of `KnownTriplet` objects.
Each entry identifies the fold, its two inputs and the middle section.

```python
from stmls.cv import KnownTriplet

folds = [
    KnownTriplet("fold_1", "section_1", "section_2", "section_3"),
    KnownTriplet("fold_2", "section_2", "section_3", "section_4"),
]
```

Use the `source_id` values from your input sections. The
[example manifest](../configs/cv.example.json) shows the same format for
the CLI. To score expression and labels in a region, pass `attribute_masks`
with one Boolean vector per validation section. Matching and geometry use
all points in the current fold before the mask restricts attribute scoring.

Use [LoadedFold and ReplayEvaluator](../src/stmls/cv/evaluation.py) with
`stmls.tune_sources` for multiple queries in a fold.
In a custom loader, record the original training counts in
`contract["full_counts"]` before subsampling. Preserve the full section
depths and record the preprocessing procedure in the checkpoint bindings.

## Results and restart

Set `output_dir` to save fold scores, the candidate list and selection
evidence. Pass `status=stmls.show_progress` to print completed folds and elapsed time.
A custom callback receives dictionaries with the stage, group,
fold, candidate and elapsed active seconds. The CLI reports progress on
standard error. Repeat the same command to reuse matching checkpoints.
Choose a new directory if the inputs, code, numerical settings or search
policy change. Cross-validation time and final reconstruction time are
recorded separately.
