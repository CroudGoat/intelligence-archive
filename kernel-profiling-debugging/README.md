# Kernel profiling and debugging

Original research guide for PyTorch, NVIDIA profilers, compiler diagnostics, correctness checks, and sanitizers. Exact source versions, commit pins, license checks, searches, and verification limits are in [PROVENANCE.md](PROVENANCE.md).

## Scope and evidence

This guide connects performance profiling with correctness debugging rather than treating a fast trace as proof of a correct program. It covers:

- `torch.profiler` and trace interpretation;
- NVIDIA Nsight Systems and Nsight Compute;
- `torch.compile`, Dynamo, and TorchInductor diagnostics;
- eager-versus-compiled correctness, gradients, numerical accuracy, and reproducibility;
- native host data races plus version-specific CUDA shared-memory/stream race diagnostics, memory errors, synchronization errors, and uninitialized memory;
- an end-to-end measure, diagnose, change, and re-measure workflow.

The behavioral statements are tied to the primary sources in the [source register](#source-register). They are not promises for every release. In particular, profiler backends, compiler logging options, CUPTI interactions, replay modes, and sanitizer address-space support are version-specific. Command lines are illustrative POSIX-shell forms; they were not executed against PyTorch, CUDA, Nsight, or LLVM installations. Check the installed tool's `--help` before using them.

No upstream code, substantial text, figures, datasets, weights, checkpoints, or model artifacts are included. The only executable example is an original standard-library Python program, [examples/numerical_benchmark.py](examples/numerical_benchmark.py).

## Tool purposes: do not use one profiler for every question

| Tool | Primary question it can answer | Important boundary |
|---|---|---|
| `torch.profiler` | Which PyTorch operators, CPU threads, and device activities dominate a trace? Can CPU events be connected to asynchronous device launches? [S01], [S02] | It is not a detailed SM-level kernel analyzer. Shape, stack, and memory collection add overhead; backend support depends on the build and device. |
| Nsight Systems (`nsys`) | What happens across the system timeline: CPU threads, OS/runtime calls, CUDA activity, NVTX ranges, and optionally communication or other collectors? [S06] | It is not a substitute for per-kernel microarchitectural metrics. Collection can perturb the application and reports can contain gaps or missing data. |
| Nsight Compute (`ncu`) | What are the occupancy, issue, memory, cache, and pipeline characteristics of selected CUDA kernels? [S07] | Metric collection and replay have overhead. It is not an end-to-end wall-clock benchmark, and its durations need not match Nsight Systems/CUPTI. |
| `torch.compile` diagnostics | Where are graph breaks, guard failures, recompilations, and compilation-time costs? What code did Inductor generate? [S02], [S03] | Compiler logs describe transformation and compilation; they do not measure steady-state kernel performance by themselves. |
| Compute Sanitizer | Are there CUDA memory-access, synchronization, shared-memory race, or uninitialized-memory problems? [S08] | A clean run is not a correctness proof. The individual tools have different coverage and do not all check memory errors. |
| LLVM sanitizers | Are there native host data races, memory errors, undefined behavior, or uninitialized native values? [S09]–[S11] | They require suitable compiler instrumentation and supported platforms. They do not directly establish Python-level or CUDA-semantic correctness. |

## 1. PyTorch profiler

### Activities, schedules, and exports

`torch.profiler` can collect CPU and available accelerator activities. Use `torch.profiler.supported_activities()` rather than assuming that every activity is available in a particular build. The pinned implementation documents CPU, CUDA, and other device activities and notes that CUDA tracing depends on CUPTI availability; with CUDA enabled but CUPTI unavailable, a legacy path can contribute CUDA time to table output without producing the same JSON trace [S01].

A profiler schedule separates waiting, warmup, and active recording steps. This is useful for keeping compilation and allocator warmup out of a steady-state trace. Treat the first compiled invocation separately: compilation can have a different cost profile and can produce much larger traces than steady-state execution [S02].

Useful collection options have different costs and purposes:

- `record_shapes=True` retains operator input-shape information and can temporarily hold tensor references;
- `with_stack=True` records source information;
- `profile_memory=True` tracks allocation and deallocation events;
- `key_averages()` aggregates events, while `export_chrome_trace()` writes a trace for a Chrome-compatible viewer [S01].

The pinned source explicitly warns that shape and stack tracing add overhead. Enable them only when they answer a question that the basic trace cannot answer. With the Kineto path in this pinned implementation, trace export is documented as exporting the last cycle in a schedule, so do not assume that every scheduled cycle is present in one export [S01].

### Reading the trace

A CPU launch event and a device execution event are different observations. Device work is commonly asynchronous, so a gap between device kernels can indicate host submission or scheduling delays, but it can also reflect synchronization, dependency, or measurement effects. Use CPU-to-device flow information, NVTX-style ranges where available, and repeated traces before assigning a cause [S01], [S02].

A high-level table is a starting point, not an optimization verdict. Aggregate time can hide a small number of launches, shape-dependent behavior, or a compilation phase. Inspect the trace and then select a narrower measurement.

## 2. `torch.compile` and Inductor diagnostics

### Graph breaks, guards, and recompilation

Dynamo tracing can split a computation at unsupported or data-dependent operations. A graph break can lose optimization opportunities; it is not necessarily an error. Guards record assumptions made during tracing, and a failed guard can cause a new compilation. Shape changes, changed constants, and other runtime assumptions are common reasons to inspect [S03].

For a small reproducer, the pinned troubleshooting guide supports selective logging through `TORCH_LOGS`, including `graph_breaks`, `guards`, `recompiles`, and `dynamic`. A POSIX-shell form is:

```bash
TORCH_LOGS="graph_breaks,guards,recompiles,dynamic" python repro.py
```

For a large model, the guide recommends `tlparse` for a high-level view and `TORCH_LOGS` for focused detail. The logging API is also available programmatically through `torch._logging.set_logs`; it is an internal API and should be treated as version-dependent [S03].

`dynamic=None` is the documented automatic mode: a shape mismatch can trigger an attempt to compile with dynamic shapes. `dynamic=True` and `dynamic=False` make the choice explicit. Recompilation limits can eventually make Dynamo run eagerly, so a sudden change in behavior is diagnostically important. Do not raise limits without measuring whether compilation cost is worth the runtime benefit [S03].

The profiler guide describes `Torch-Compiled Region` and `CompiledFunction` events. Their presence and fields depend on the PyTorch version, compiled region, and autograd involvement. Use them as trace hints, with compiler logs as the more explicit diagnostic [S02].

### Compilation time and Inductor code

The first invocation can include compilation, and later recompilations can also be expensive. The pinned guide offers `torch._dynamo.utils.compile_times()` as a non-graphical way to inspect frontend/backend compilation metrics without profiler overhead. This is an internal utility; check its availability in the installed release [S02], [S03].

For Inductor investigation, the pinned documentation lists environment controls including:

- `TORCHINDUCTOR_UNIQUE_KERNEL_NAMES=1` for more descriptive generated kernel names, with a compilation-cache tradeoff;
- `TORCHINDUCTOR_BENCHMARK_KERNEL=1` for the Inductor kernel benchmark harness;
- `TORCHINDUCTOR_MAX_AUTOTUNE=1` for more autotuning candidates, with additional compilation time and no guaranteed speedup;
- `TORCH_LOGS` entries such as `kernel_code`, `schedule`, and `fusion` for generated-code, scheduling, and fusion diagnostics [S03].

These controls are investigation aids, not universal performance switches. Inspect the generated code and profile the selected kernel before changing the compiler configuration.

### Correctness isolation

PyTorch's troubleshooting guide recommends running the same case without `torch.compile` to distinguish a user or backend error from a compiler-path error [S03]. For accuracy-related compiler failures, the guide mentions `TORCHDYNAMO_REPRO_LEVEL=4`, but explicitly cautions that it may not identify the problematic subgraph. Treat minification and reproducer generation as advanced diagnostics, not guaranteed proof [S03].

## 3. NVIDIA Nsight Systems and Nsight Compute

### Nsight Systems: system timeline

Nsight Systems is the first choice when the important question is where time goes across the application, not which instruction or cache path a single kernel took. Its user guide supports focused collection, NVTX ranges, CPU and CUDA traces, and post-collection statistical reports [S06].

An illustrative collection and summary sequence is:

```bash
nsys profile --trace=cuda,nvtx -o system python train.py
nsys stats --report cuda_gpu_kern_sum system.nsys-rep
```

Use a short, representative region or a workload with a fixed number of iterations. The report can be opened in the Nsight Systems analysis interface for timeline inspection. Check the installed CLI for supported trace names, report names, output options, and privilege requirements.

CUPTI interaction is version-specific. In the Nsight Systems 2026.6 documentation, CUDA trace collection uses single-subscriber mode by default; collecting CUDA trace alongside another CUPTI client requires compatible multi-subscriber support on both sides, and the documented multi-subscriber mode requires CUDA driver 13.3 or newer. If that is not available, disable one of the CUDA tracers rather than assuming both reports will be complete [S06]. This is especially relevant when combining PyTorch profiling with Nsight Systems.

### Nsight Compute: selected kernel analysis

Nsight Compute collects metrics for selected kernels and can replay a launch when the requested counters cannot be collected in one pass. The default/basic set is smaller; `--set full` requests the full set. More metrics can mean more replay passes, more memory save/restore work, and greater disturbance. Start with the basic set or a targeted section, then broaden only for a small set of kernels [S07].

An illustrative filtered invocation is:

```bash
ncu --target-processes all --kernel-name regex:triton --launch-count 1 --set full -o kernel python train.py
```

Replace `triton` with a name observed in a trace, quote the expression appropriately for the shell, and verify all options with `ncu --help`. For distributed or child-process workloads, process-tree selection and per-rank report handling matter; do not assume that profiling the parent captures every rank [S07].

The pinned Compute Triage guide recommends validating metric trustworthiness, using a minimal representative workload, addressing the largest current limiter, changing one thing at a time, and re-profiling. It also warns that debug builds can change code generation and timings and that source correlation needs suitable line information. Use release-optimized binaries with line info when source-level attribution is required [S07].

Do not expect identical durations from Nsight Compute and Nsight Systems/CUPTI. The pinned Nsight Compute guide describes different measurement methods and notes that Nsight Compute can serialize launches while Nsight Systems does not. Use each tool's duration in its own context and investigate discrepancies rather than averaging them [S07].

## 4. Correctness debugging

### Establish an oracle and isolate the failing path

1. Record the PyTorch version or commit, Python and native library versions, device, backend, input shapes and dtypes, compile mode, seeds, and relevant precision flags.
2. Run the smallest case that preserves the failure. Compare eager and compiled execution with identical inputs and model state, including forward outputs, loss, and gradients where applicable.
3. If the failure occurs without compilation, investigate the model, data, backend, or native dependency first. If it occurs only with compilation, inspect graph breaks, guards, generated graphs, and Inductor output [S03].
4. Use explicit numerical comparisons. In the pinned implementation, `torch.testing.assert_close` uses `|actual - expected| <= atol + rtol * |expected|` for finite real strided values, with separate device, dtype, layout, and NaN checks. Specify tolerances appropriate to the operation and dtype; do not silently enable `equal_nan=True` [S12].
5. For small differentiable functions, `torch.autograd.gradcheck` compares autograd results with numerical finite differences; `gradgradcheck` extends the idea to second derivatives. These checks are useful oracles for suitable functions, not a universal proof for every operator or workload [S12].

Autograd anomaly mode can add forward-operation tracebacks and optionally check backward computations for NaNs. The pinned source warns that it slows execution and should be used for debugging [S12].

### Numerical issues

PyTorch's numerical-accuracy note states that floating-point arithmetic has limited precision and that addition and multiplication are not associative. Consequently, mathematically equivalent expressions can differ, and bitwise equality is not guaranteed across releases, commits, platforms, or CPU and GPU execution [S04].

The same note documents several concrete failure modes:

- batched and slice computations can use different reduction orders;
- intermediate values can overflow even when the final mathematical result is representable;
- different backends can produce finite or non-finite results near dtype limits;
- linear-algebra routines can behave unpredictably for non-finite or ill-conditioned inputs, and higher precision can help without solving every case [S04].

Check inputs and intermediates with `torch.isfinite` where appropriate, especially before linear algebra. Use a higher-precision reference when it is meaningful for the operation, but do not treat it as a universal ground truth. Record whether TF32, reduced-precision reductions, mixed precision, or a particular SDPA backend is active; the pinned numerical note describes backend- and version-dependent precision behavior [S04].

A useful numerical debugging sequence is: inspect dtypes and non-finite values, compare against a controlled reference, test forward and backward separately, then change one precision or backend setting at a time. Performance gains from reduced precision do not make a numerical discrepancy acceptable by themselves.

### Reproducibility is not correctness

PyTorch's reproducibility note recommends controlling random sources and selecting deterministic algorithms where available. It distinguishes cuDNN algorithm benchmarking from cuDNN deterministic selection, and notes that deterministic operations can be slower and that some operations may lack a deterministic implementation [S04].

For debugging, seed the relevant Python, PyTorch, CUDA, NumPy, and other library generators as applicable. Use `torch.use_deterministic_algorithms` deliberately and read the operation-specific documentation. In the pinned guide, fused attention backends have different backward determinism behavior, and `warn_only=False` is needed to enforce the documented deterministic path rather than merely warn [S04]. Uninitialized-memory filling can also affect performance [S04].

Even a repeatable run can be wrong. Determinism reduces one source of variation; it does not establish numerical agreement across devices or prove that the algorithm is correct.

## 5. Race conditions and sanitizers

### Choose the sanitizer for the memory model

| Problem | Tool and purpose | Qualification from the pinned sources |
|---|---|---|
| Native host data race | LLVM ThreadSanitizer, `-fsanitize=thread` [S09] | Requires compiler instrumentation and a runtime; supported platforms and linking arrangements are limited. Uninstrumented code can reduce visibility and produce misleading reports. |
| Native host memory error | LLVM AddressSanitizer, `-fsanitize=address` [S10] | Detects errors such as out-of-bounds accesses and use-after-free in instrumented native code; it is not a CUDA memory checker. |
| Native undefined behavior | LLVM UndefinedBehaviorSanitizer, `-fsanitize=undefined` [S10] | The check groups are configurable. The LLVM 20.1.8 documentation notes that floating-point division by zero is not part of the default `undefined` group. |
| Native uninitialized value use | LLVM MemorySanitizer [S11] | Requires comprehensive instrumentation, including dependencies; the documentation describes this as difficult to achieve and warns about false reports otherwise. |
| CUDA memory access or leak | Compute Sanitizer `memcheck` [S08] | Can distinguish precise and imprecise reports. Leak checking requires the documented option; padding can increase device memory pressure. |
| CUDA shared-memory race | Compute Sanitizer `racecheck` [S08] | In the 2026.4.0 documentation, racecheck detects hazards in on-chip shared memory and reports WAW, WAR, and RAW hazards. It does not perform memory-access error checking. |
| CUDA synchronization misuse | Compute Sanitizer `synccheck` [S08] | Checks synchronization primitives; it does not perform memory-access error checking. |
| CUDA uninitialized device memory | Compute Sanitizer `initcheck` [S08] | Default checking is device global memory; the documented address-space option can select shared memory or both. It does not perform memory-access error checking. |

The documented `racecheck` coverage used here is **on-chip shared-memory hazards**. This guide does not claim general global CUDA-memory race detection; use the exact tool and version-specific coverage for the memory model being investigated.

Illustrative CUDA commands are:

```bash
compute-sanitizer --tool memcheck --leak-check full python train.py
compute-sanitizer --tool racecheck python train.py
compute-sanitizer --tool synccheck python train.py
compute-sanitizer --tool initcheck python train.py
```

Run `memcheck` first when memory safety is in question, as the Compute Sanitizer guide recommends for the other tools. Use the installed release's help to confirm options and platform support. These commands were not run for this guide [S08].

PyTorch also documents a **prototype** CUDA Stream Sanitizer. Setting `TORCH_CUDA_SANITIZER=1` can report possible tensor accesses from different streams with operator and allocation context. The feature is explicitly early-stage and subject to change; it is not a general replacement for Compute Sanitizer or for stream-correct program design [S05].

For native code, use the sanitizer flags with a supported Clang build and instrument the relevant dependencies as required. Do not interpret a clean Python-level run as evidence that native extensions or CUDA kernels are race-free. Sanitizer reports can have false positives, unsupported paths, or incomplete attribution; reproduce and minimize reports before changing synchronization [S08]–[S11].

## 6. End-to-end performance-debugging workflow

1. **Freeze the baseline.** Record hardware, driver/toolkit, PyTorch and compiler versions, build type, input shapes/dtypes, seeds, precision settings, and the exact command. Keep a known-good result for comparison.
2. **Make a minimal representative workload.** Include the operation of interest and enough repeated work to observe steady state. Separate first-invocation compilation from later iterations. Add correctness checks before optimization.
3. **Measure without assuming profiler neutrality.** Use warmup and repeated trials; synchronize device work before host-side timing when appropriate. Report the spread, not just one fastest run. Do not compare a profiled wall-clock time directly with an unprofiled time and call the difference a speedup.
4. **Gate on correctness.** Compare eager and compiled outputs and gradients with explicit tolerances; inspect NaN/Inf and relevant numerical settings. If correctness fails, debug that before performance tuning [S03], [S04], [S12].
5. **Profile with PyTorch.** Capture a steady-state trace, inspect CPU/device activities and hotspots, and add shapes or stacks only when needed. Profile compilation separately if cold start is the problem [S01], [S02].
6. **Diagnose compilation when present.** Use graph-break, guard, recompilation, and dynamic-shape logs; inspect compilation metrics and then Inductor code for a specific hotspot [S02], [S03].
7. **Use Nsight Systems for system context.** Collect a focused CUDA/NVTX trace and inspect CPU/GPU gaps, dependencies, and communication where relevant. Resolve CUPTI subscriber constraints before interpreting missing CUDA events [S06].
8. **Use Nsight Compute for the selected kernel.** Start with basic or targeted metrics, validate that readings are plausible, and broaden to full collection only for a small launch set. Check launch filtering, replay mode, source correlation, and duration semantics [S07].
9. **Run correctness sanitizers as appropriate.** Use native ASan/TSan/UBSan/MSan for native code and Compute Sanitizer tools for CUDA memory, synchronization, shared-memory races, and initialization. Consider the prototype PyTorch stream sanitizer for tensor-stream questions [S05], [S08]–[S11].
10. **Change one variable and repeat.** Re-run the same correctness checks, benchmark, and relevant profiles. Keep the change only when the measured effect and correctness evidence support it; then reassess the new dominant bottleneck.

A compact symptom map:

| Observation | First investigation |
|---|---|
| Device idle gaps with expensive host submission | PyTorch trace plus Nsight Systems timeline [S01], [S06] |
| One or a few kernels dominate device time | Nsight Compute on those launches [S07] |
| Recompilation or cold-start spikes | `torch.compile` logs and compilation metrics [S03] |
| Intermittent output or stream-dependent results | Deterministic tests plus the appropriate race/synchronization sanitizer [S04], [S05], [S08], [S09] |
| NaN, Inf, or tolerance failures | Numerical and gradient checks, not a performance profiler [S04], [S12] |

## 7. Original standard-library example

[examples/numerical_benchmark.py](examples/numerical_benchmark.py) uses only the Python standard library. It deliberately sums `[1e16] + [1.0] * 1000 + [-1e16]` with an explicit left-to-right float accumulator and compares the result with `math.fsum`. In the recorded run, the explicit loop produced `0.0` and `math.fsum` produced `1000.0`; the program asserts the latter and reports repeated `timeit` timings.

This is an original numerical demonstration, not a PyTorch benchmark and not a claim that one summation algorithm is always faster. The observed timings depend on the interpreter and machine. Run it from this topic directory with:

```bash
python examples/numerical_benchmark.py
```

The exact environment, output, and verification limits are recorded in [PROVENANCE.md](PROVENANCE.md).

## Source register

The following are 12 primary-source entries. Companion pages and exact commit-pinned file URLs are listed in [PROVENANCE.md](PROVENANCE.md).

| ID | Primary source and version |
|---|---|
| S01 | [PyTorch profiler implementation and API documentation](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/torch/profiler/profiler.py), PyTorch `v2.16.0`, commit `27e20e8715c941909a0fabc8d9efb408936a04b1`. |
| S02 | [Profiling to understand `torch.compile` performance](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/user_guide/torch_compiler/torch.compiler_profiling_torch_compile.md), PyTorch `v2.16.0`, same commit. |
| S03 | [`torch.compile` troubleshooting and TorchInductor GPU profiling](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/user_guide/torch_compiler/torch.compiler_troubleshooting.md), PyTorch `v2.16.0`, same commit. |
| S04 | [PyTorch numerical accuracy and reproducibility notes](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/notes/numerical_accuracy.md), PyTorch `v2.16.0`, same commit. |
| S05 | [PyTorch CUDA Stream Sanitizer prototype documentation](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/cuda._sanitizer.md), PyTorch `v2.16.0`, same commit. |
| S06 | [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html), documentation set displayed as `v2026.6`; release notes also include `2026.6.1` highlights. |
| S07 | [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html), documentation displayed as `v2026.4.1`; CLI and triage companions are listed in PROVENANCE. |
| S08 | [NVIDIA Compute Sanitizer guide](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html), documentation displayed as `v2026.4.0`. |
| S09 | [LLVM ThreadSanitizer documentation](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/ThreadSanitizer.rst), LLVM `llvmorg-20.1.8`, commit `87f0227cb60147a26a1eeb4fb06e3b505e9c7261`. |
| S10 | [LLVM AddressSanitizer](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/AddressSanitizer.rst) and [UndefinedBehaviorSanitizer](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/UndefinedBehaviorSanitizer.rst), LLVM `llvmorg-20.1.8`, same commit. |
| S11 | [LLVM MemorySanitizer documentation](https://github.com/llvm/llvm-project/blob/87f0227cb60147a26a1eeb4fb06e3b505e9c7261/clang/docs/MemorySanitizer.rst), LLVM `llvmorg-20.1.8`, same commit. |
| S12 | [PyTorch gradcheck mechanics](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/notes/gradcheck.md), [testing API](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/docs/source/testing.md), and [autograd anomaly implementation](https://github.com/pytorch/pytorch/blob/27e20e8715c941909a0fabc8d9efb408936a04b1/torch/autograd/anomaly_mode.py), PyTorch `v2.16.0`, same commit. |

See [PROVENANCE.md](PROVENANCE.md) for license verification, fetched-content hashes, search history, example results, and unresolved verification limits.
