# Engine selection

All three binaries accept these keys in the `backend_toml` sent by the coordinator. Both keys default to `true`.

```toml
enable_ane = true
enable_metal = true
```

| Binary | Effect |
| --- | --- |
| `quip-metal-msa` | Can use Metal, ANE, or both for separate jobs |
| `quip-metal-sa` | Uses Metal. `enable_ane` has no effect on jobs. |
| `quip-metal-gibbs` | Uses Metal. `enable_ane` has no effect on jobs. |

To use only Metal, set `enable_ane = false`, or start `quip-metal-msa` with `--no-ane`. The flag sets `enable_ane = false` before the first job. To use only ANE for MSA, set `enable_metal = false`.
Disabling Metal for SA or Gibbs is invalid because those algorithms have no ANE engine. Disabling both engines is also invalid.

The miner keeps one coordinator connection and one identity. Each job goes to one engine and returns at most one result.
For one `--solve` job, Metal takes priority when it can run the job. ANE handles jobs that cannot use Metal.
In a stream, a model of 6,016 nodes or fewer goes to ANE first and spills to Metal. A larger model goes to Metal first and spills to ANE.
Metal keeps its batched stream. The router reserves at most one job for ANE.
A bounded queue lets ready Metal work pass a job that must wait for ANE.

Engines open on first use. An engine set to off stays closed. Metal also leaves its load probe off.
The miner reads the settings when it assigns each job. A later change does not move a job already assigned to an engine.
The existing `utilization` and `yielding` keys control Metal, including when it opens after the first config.

ANE accepts unit values from `{-1,0,1}`, at most 128 reads, at most 163,840 edges, and nonzero degree 20.
The ANE worker also checks its program and memory limits. Eligible jobs can still fail those later checks.
A job outside ANE limits can use Metal if the settings permit Metal and the job fits its limits. Jobs outside every enabled engine return a capacity error.
`quip-metal-msa` advertises the device's capacity node limit (or `--max-nodes` when set), and Metal runs unit models past its 6,016-node threadgroup frame on its spilled unit kernel.
Within the ANE's 16,384-node limit, the ANE's coefficient, read, edge, and degree limits decide whether it can take a job.
The miner accepts unit models of 6,017 to 16,384 nodes with at most 128 reads. They go to Metal first and spill to ANE when Metal is busy or off.

Invalid TOML or an invalid engine selection closes admission until valid settings arrive. The first affected job returns a device fault with a config reason.
The core `apply_config` interface returns no status, so the miner cannot reject the `Configure` frame itself.
A device fault follows the existing session error path. It can end the session before a replacement config arrives.

`--capabilities` opens neither engine. For MSA, `--check` tests both default engines. For SA and Gibbs, it tests Metal.
The MSA binary contains its own hidden ANE worker entry point. It needs no separate worker binary on the path.

## Measured workload policy

For finite batches of 300 Advantage2 jobs at 64 reads and 14,336 sweeps,
use `enable_metal = true` and `enable_ane = false`. Four balanced rounds
produced 4.609 valid proofs per second on Metal alone and 3.811 with both
engines. Each window includes queue drain. The combined runs sent 13 of
1200 jobs to ANE.

This policy applies to the measured batch mix. It does not establish a gain
for an endless stream or a different mix. The engine flags still default to
true. If a workload needs ANE, the router keeps its one-job slot and Metal
batching. See the [study report](perf/2026-09-21-coloring-router.md) for
uncertainty, per-window results, and limits.
