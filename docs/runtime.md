# Running STMLS

## Command-line workflow

After installing STMLS, [prepare one folder per section](input_format.md)
and edit the two example manifests to match your data. Each manifest resolves
relative paths from its own directory. Run these commands from the repository root.

```bash
python -m stmls cv configs/cv.example.json
python -m stmls predict configs/predict.example.json
```

1. [Select parameters](../configs/cv.example.json). The example uses four
   registered sections in `../prepared/known_1` through `../prepared/known_4`.
   It holds out sections 2 and 3 in turn, using their immediate neighbors.
   [Cross-validation](cross_validation.md) selects `eta_0`, `gamma`, `alpha`
   and `pi` for the group. STMLS writes the complete method configuration to
   `../selection/example_group/selected_method.json`.
2. [Reconstruct a section](../configs/predict.example.json). The `method_file`
   field points to the selected configuration. The example generates 5,000
   cells or spots midway between sections 1 and 2 and saves the results in
   `../predictions/example_run`. Add entries to `queries` for more depths
   between the same two sections. For a new pair, add an entry to `pairs`.

The examples use 3D coordinates and allow variation in depth. For flat sections,
adjust the [task settings](cross_validation.md#task-settings) before selection.
Give each pair a unique `pair_id` and each query within a pair a unique
`query_id`. Both IDs serve as directory names.

## Reuse a fitted pair in Python

After the selection step above, you can also run predictions directly.
`fit_pair` computes the expression representations and anchors once.
Each call to `predict` uses the requested depth and number of observations.

```python
import json
from pathlib import Path

import stmls

selection = Path("../selection/example_group/selected_method.json")
method = stmls.MethodConfig(**json.loads(selection.read_text(encoding="utf-8")))
left = stmls.SliceData.from_folder("../prepared/known_1")
right = stmls.SliceData.from_folder("../prepared/known_2")

with stmls.fit_pair(left, right, method, status=stmls.show_progress) as pair:
    for name, t in [("early", 0.25), ("middle", 0.5)]:
        query = stmls.Query(n_points=5000, t=t, query_id=name)
        result = pair.predict(query, status=stmls.show_progress)
        result.save(f"../predictions/{name}.npz")
```

For multiple pairs, the prediction command and `stmls.run_pair_jobs` use
separate worker processes. A worker fits one pair and generates its queries
in sequence. In a Python script, call `run_pair_jobs` inside an
`if __name__ == "__main__":` block. Supply a `PairJob` with `left`, `right`
and `method` in its payload and one `QueryJob` per query. For inputs stored
on disk, include both files from each folder in `PairJob.source_files` so
STMLS can check them on restart. The command line collects these paths
automatically.

## Optional acceleration

Pass `accelerate=True` to `fit_pair` or `stmls.predict` to cache intermediate
results within a pair. In a Python script, put the calls in a function and
invoke it under `if __name__ == "__main__":`. This allows STMLS to solve
the two assignments in separate CPU processes. Notebooks use the same
vectorized operations in a single process.

## Resources

Set these options in `RuntimeConfig` or the `runtime` field of a manifest.

- `device="auto"` uses CUDA when available. Use `device="cpu"` for CPU execution.
  Batch prediction on CUDA requires a CUDA build of PyTorch and `nvidia-smi`.
  `gpu_index` selects a visible CUDA device. To share it with other GPU
  workloads, set `external_gpu_policy="allow"`.
- `workers="auto"` limits parallel prediction by the number of pairs, available
  CPUs, system RAM and GPU memory. The default is four numerical threads per
  worker. The planner reserves 2 GiB of RAM and 1 GiB of GPU memory and budgets
  4 GiB of RAM and 1 GiB of GPU memory per worker. Adjust these estimates after
  measuring memory use on a representative pair.
- `candidate_rows`, `diagnostic_rows`, `mls_batch` and `inference_batch` set
  the sizes of computational batches. Smaller batches can reduce peak memory use.

## Prediction outputs and restart

`aggregate.json` summarizes progress and timing in the prediction directory.
For each completed query, `pairs/<pair_id>/queries/<query_id>/receipt.json`
lists the paths and checksums of `prediction.npz` and `audit.json`.
See [prediction arrays](input_format.md#read-a-prediction) for the stored fields.

To pause batch prediction, create `PAUSE_REQUEST.json` in the prediction
directory. Workers finish their current queries. Remove the file and repeat
the command to resume. STMLS checks completed outputs and runs pending queries.
Use a new directory when changing inputs, queries, method parameters, software
versions or numerical settings. Worker count and CPU placement can change
between runs.

`known_total_algorithm_seconds` sums recorded fitting and prediction time
across attempts and workers. `coordinator_wall_seconds` measures elapsed time
for the current invocation, including worker startup and I/O. Parallel workers
can accumulate more computation time than elapsed time. The direct Python API
reports fitting and prediction time separately in `pair.fit_timing` and
`result.timing`. Cross-validation records its own elapsed time.
