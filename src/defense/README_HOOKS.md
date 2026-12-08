# DefenseHook Integration Guide for FedHEP

`HierarchicalEnsembleEngine` delegates Byzantine filtering, clustering-signal sanitization, and robust aggregation to a pluggable `DefenseHook` (`src/defense/hooks.py`), so defense modules inherit every FedHEP personalization, partial-participation, and model-caching update automatically without duplicating `run_round()`.

## Plugging In a Custom Defense

```python
from src.core.hierarchical_ensemble_engine import HierarchicalEnsembleEngine
from src.defense import DefenseHook, RoundContext

class MyCustomDefense(DefenseHook):
    def pre_filter_client_update(self, round_num, client_id, state, delta, ctx: RoundContext):
        # Return (False, state) to drop/quarantine this client before clustering & aggregation
        if not torch.isfinite(delta).all():
            state.is_confirmed_malicious = True
            return False, state
        return True, state

    def aggregate_global(self, round_num, client_states, reference, ctx: RoundContext):
        # Use ctx.param_slices to inspect/filter backbone vs. heads independently
        deltas = [s.weights - reference for s in client_states]
        # Return None to fall back to the engine's standard aggregator
        return reference + my_robust_combine(deltas, ctx.param_slices)

engine = HierarchicalEnsembleEngine(config, topology, aggregator, device=device, defense_hook=MyCustomDefense())
```

## Hook Lifecycle Per Round

1. **`_select_participants()` / `_distribute_models()`** builds `RoundContext` containing `root_reference`, `parent_references`, `param_slices` (`backbone`, `root_head`, `parent_head`, `local_head`, `buffers`, `primary_classifier`), `clients_state`, and `active_masks`.
2. **`pre_filter_client_update(round_num, client_id, state, delta, ctx)`** runs immediately after each client's local update. Rejected updates never enter `all_client_deltas` / `all_root_head_deltas`, cluster aggregation, or global aggregation.
3. **`filter_clustering_signals(round_num, signals, ctx)`** sanitizes the delta dict passed into adaptive clustering (both Root-head agglomerative clustering and full-model `build_update_similarity`).
4. **`aggregate_cluster(round_num, head_id, member_states, reference, ctx)`** runs Tier-1 intra-cluster aggregation. Return a flat weight tensor or `None` to fall back to the engine default.
5. **`aggregate_global(round_num, client_states, reference, ctx)`** runs Tier-2 global aggregation (`self.server_weights`).
6. **`get_round_metrics(round_num, ctx)`** merges defense telemetry (e.g. `isolated_clients`) into the evaluated round metrics row.

## Parameter Slices for Subspace / Backbone Defenses

`ctx.param_slices` (`ParameterSlices`) partitions `model_to_vector` indices cleanly across `backbone`, `root_head` (`fc2_root`), `parent_head` (`fc2_parent`), `local_head` (`fc2_local`), and `buffers` (`BatchNorm` running stats), enabling separate filtering of backbone parameters vs. classifier rows or coordinate-level masking of inactive classes without trusting unverified masks on shared coordinates.
