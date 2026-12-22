# Parameter Server module — ablation plan quick reference

This is the detailed companion to Section VI of `report/IEEE_report_draft.md`.

## Modes
| `--mode` | What it does | Matches |
|---|---|---|
| `sync` | Barrier: waits for all N workers' gradients, averages, applies once | Paper's "Synchronous" PS |
| `async` | Applies every gradient immediately, no staleness correction | Paper's "Asynchronous" PS |
| `staleness_bounded` | Same as `async`, but down-scales gradients once staleness exceeds `--max-staleness` | **Our improvement** |

## Ablation command
```bash
for k in 0 1 2 4 8; do
  python -m src.parameter_server.run_ps_experiment \
    --model resnet50 --mode staleness_bounded --num-workers 4 \
    --epochs 20 --max-staleness $k
done
```
(`scripts/run_ps_sweep.sh` does this for all 3 models automatically.)

## What to look for in the results
In `results/parameter_server/ps_results.csv`, for each `k`:
- `test_accuracy` should trend upward as `k` decreases (more aggressive staleness correction)
- `train_time_sec` should trend upward as `k` decreases (closer to sync's cost)
- `server_updates_scaled_down` tells you how often staleness actually exceeded the budget — if this is always 0, your workers aren't actually falling behind each other enough for the mechanism to matter (try more workers, or a slower/heavier model, to induce more staleness variance)

The "good" result for the report is a `k` where accuracy is close to `sync`'s while time is close to `async`'s — i.e., better positioned on the accuracy-vs-time plane than either baseline alone. If no such `k` exists in your data, that is also a valid, reportable finding — describe why (e.g., "staleness rarely exceeded even k=0 because the workers started an episode at the exact same version by design" — this is worth noting explicitly, since it would mean the mechanism under test rarely activates, see also the note above about increasing worker count to induce more staleness).
