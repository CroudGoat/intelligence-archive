# Kernel benchmarking and reproducibility

## Purpose and evidence policy

This topic collects a single, practical method for evaluating GPU and distributed kernels without turning one fast-looking number into a general claim. The unit of analysis is a **measurement contract**: a specified implementation, input, correctness criterion, execution scope, environment, timing boundary, and statistical summary. A speedup is meaningful only when those parts are held fixed or explicitly changed.

The prose is original synthesis. It links to primary papers and official documentation, but vendors no upstream source code, substantial text, figures, datasets, weights, checkpoints, or other artifacts. Numerical statements about a particular run are identified as such; no upstream performance result is reproduced here. Exact source versions, commit pins, license checks, searches, and verification limits are in [PROVENANCE.md](PROVENANCE.md). The small [benchmark_accounting.py](benchmark_accounting.py) example is original, standard-library-only host code, not a GPU benchmark.

## 1. Start with a benchmark contract

Before timing, write down the question and the observable that will answer it. Latency, throughput, energy per operation, and tail latency are different observables. A kernel can improve one while worsening another.

A useful contract contains:

- **Implementation identity:** source commit or patch identifier, build type, compiler and flags, library and driver versions, and any generated code.
- **Workload identity:** shape, element count, data type, layout, strides, alignment, input values or a deterministic generator and seed, batch size, grid and block dimensions, streams, and whether inputs are reused.
- **Correctness identity:** reference semantics, required exactness or tolerance, edge cases, and the synchronization point at which outputs are inspected.
- **Execution identity:** cold versus warm state, number of warmup calls, iteration count, repetition count, order of alternatives, and whether other work shares the device.
- **Environment identity:** hardware and accelerator identifiers, OS, CPU topology, GPU clocks and power state, driver, MPS/MIG configuration, and relevant background activity.
- **Measurement identity:** host wall clock, device-event interval, profiler counter, or a combination; units; synchronization boundaries; and whether allocation and host dispatch are included.
- **Analysis identity:** raw samples, summary statistics, paired comparisons, tails, failures, and the seed used for any randomized order.

The central design rule is to change one controlled variable at a time. If an implementation changes both an algorithm and its launch configuration, report the combined effect rather than assigning it to one cause without an ablation.

## 2. Correctness is a gate, not a footnote

A fast kernel with the wrong output is not a successful optimization. Establish correctness before collecting performance samples, and keep the correctness result beside every timing result.

### Reference and comparison rules

Use an independent reference where practical: a simple loop, a high-precision calculation, a mathematically equivalent formulation, or a previously validated implementation. Do not use the implementation under test as its own only oracle. Specify whether the requirement is bitwise equality, exact integer equality, or a dtype- and operation-appropriate floating-point tolerance. Reduction order, fused operations, and non-deterministic scheduling can make bitwise equality inappropriate even when the result is valid.

Include empty and singleton inputs, negative and zero values, odd shapes, non-contiguous views, boundary indices, large magnitudes, and special floating-point values where the kernel supports them. Test both the values and the shape/layout contract. A result can have the right length but the wrong layout.

PyTorch's pinned testing documentation exposes `torch.testing.assert_close` and related helpers as examples of explicit comparison machinery [S6]. The choice of helper does not remove the need to state the tolerance and the operation being tested.

### Asynchronous failures and output inspection

CUDA kernel launches are asynchronous. The CUDA programming guide explains that an asynchronous call's immediate return code cannot report every device-side failure; synchronization and a subsequent error check are needed [S1]. Thus:

1. check launch/configuration errors at the appropriate point;
2. synchronize the relevant stream or device before inspecting output;
3. check the synchronization/result error as well as the launch error; and
4. only then compare the output.

A profiler replay or a successful host return is not a correctness proof. Likewise, a timing loop must not accidentally measure only launch submission while the device is still running unrelated work.

## 3. Warmup and timing methodology

### Cold, warm, and steady state are different measurements

First use can include lazy initialization, module loading, allocator setup, code loading, and cache filling. Later calls can have different clock, cache, and allocator states. The CUDA guide specifically recommends at least one warmup iteration when autotuning or lazy loading would otherwise contaminate timing [S1]. Google Benchmark exposes a warmup interval whose samples are discarded [S5], and PyTorch's pinned timer documentation describes warmup, synchronization, and replicates [S6]. These are implementation-specific facilities, not a universal recipe.

Use separate labels for **cold**, **warmup**, and **steady-state** measurements. Warm up long enough to reach the regime of interest, but do not assume that a fixed number of calls is sufficient for every shape or device. If cold-start behavior matters to the application, report it separately instead of hiding it in a warm average.

### Choose the timing boundary deliberately

There are at least three different clocks or scopes:

- host wall-clock time around a call, including host dispatch and possibly synchronization;
- a device-event interval around work in a particular stream; and
- hardware/profiler counters and replay passes, whose collection can itself change execution.

CUDA events can record points in a stream and provide elapsed device time after the stop event completes [S1]. Use the event scope that matches the question. If host launch overhead matters, measure it separately; if device execution matters, do not substitute an unsynchronized host interval.

Batching can reduce timer overhead, but a single very long average hides variation. Use enough iterations to make the timer's cost small relative to the measured work, then retain multiple independent repetitions. Report the iteration count and timer method with every result. PyTorch's pinned timer implementation illustrates the tradeoff between block size, timer overhead, and replicate count [S6]; it is not a reason to copy its algorithm.

Google Benchmark also distinguishes real time, process CPU time, and manual timing, and describes manual timing for APIs such as GPU execution [S5]. The important point is semantic: a CPU-time counter and a wall-clock interval answer different questions, especially with threads or asynchronous device work.

## 4. GPU clocks, power, and measurement noise

### Record the state, not just the time

GPU frequency and power can change with workload, temperature, driver policy, and other clients. Nsight Compute's reproducibility section notes that SM and memory clocks influence metrics and that prior kernel execution and replay pass can matter [S2]. It attempts clock control in some configurations, but hardware or driver thermal throttling can override the selected control. Cache flushing, kernel serialization, and replay are also collection controls, not neutral details [S2].

For each run or a clearly defined sampling campaign, record:

- accelerator UUID and device/MIG identity;
- driver, CUDA/runtime, profiler, and library versions;
- current SM and memory clocks, requested or locked clock limits, and throttle reasons where available;
- power draw, temperature, utilization, and power-management mode;
- MPS, MPS server, time-sharing, or other sharing arrangements; and
- background compilation, monitoring, other jobs, and the measurement interval.

NVML's pinned device-query reference exposes current clock information, power usage in milliwatts, temperature, and total energy in millijoules since driver reload [S4]. A power reading is a rate sample; it is not the accumulated energy counter. For energy per kernel, use a defined energy baseline and end reading, or a timestamped power-integration method with its sampling interval and uncertainty stated. Do not divide one power sample by an unrelated duration and call the result energy.

### Treat noise as part of the experiment

Google Benchmark's pinned variance guide lists frequency scaling and boosting, CPU migration and context switches, SMT interactions, cache interference, and NUMA effects among possible noise sources [S5]. Its random-interleaving documentation describes interleaving repetitions of alternatives to reduce sensitivity to slow system-state changes [S5]. These are useful design ideas, not permission to disable security or isolation mechanisms without considering their costs.

A noisy-measurement protocol should therefore:

1. keep the machine and workload as stable as practicable;
2. randomize or alternate the order of A and B within repeated rounds;
3. retain every round, including slow and failed rounds;
4. report spread and tails, not only the best or average result; and
5. repeat the complete experiment after a reboot or on a second machine when making a general claim.

Nsight Systems adds another warning for distributed traces: UTC-based alignment can be coarse, while same-machine timestamp-counter alignment and the experimental vClock plugin have different accuracy and scope [S3]. Check the alignment source and validate it with events known to coincide. Do not silently merge reports from different clocks.

## 5. Memory bandwidth and roofline analysis

### Define the quantities before drawing a roof

For a chosen level of the memory hierarchy, let:

- `W` be useful work, with an explicitly stated unit such as floating-point operations or instructions;
- `M` be actual memory traffic in bytes at that level;
- `t` be the measured execution time; and
- `I = W / M` be arithmetic intensity in work per byte.

Then achieved work rate is `P = W / t`, achieved bandwidth is `B = M / t`, and a roofline bound can be written as:

```text
P <= min(P_peak, B_peak * I)
```

Here `P_peak` and `B_peak` must use compatible work and byte units. The ridge intensity is `I_ridge = P_peak / B_peak`. These are accounting identities and bounds, not a guarantee that a kernel will attain either boundary.

The original Roofline report by Williams, Waterman, and Patterson is the primary model reference [S7]. Ding, Awan, and Williams extend the idea to instruction throughput and memory transactions across GPU memory hierarchies [S8]. Nsight Compute's roofline documentation describes arithmetic intensity, memory-bandwidth and peak-performance boundaries, a ridge point, and achieved points [S2]. Use the operation definition appropriate to the kernel; a FLOP-centric chart can be misleading for integer- or instruction-dominated work.

### Count traffic honestly

Do not equate the number of tensor elements with bytes moved from DRAM. State whether the count is logical requests, cache-line/sector traffic, or actual traffic crossing a specified interface. Include reads and writes, reuse, duplication, alignment, vector width, cache hits and misses, and any compression or conversion. A kernel can look compute-bound on a logical FLOP count while being limited by memory transactions, or vice versa.

McCalpin's STREAM material is a useful primary reference for sustainable, out-of-cache memory-bandwidth measurement and for the need to state byte-counting conventions [S9]. The inspected source identifies revision **5.10** and carries its own license and run-rule conditions. STREAM is a synthetic measurement, not a universal bandwidth ceiling for every access pattern. Its unit-stride and cache assumptions should not be silently transferred to irregular GPU kernels. No STREAM code or result table is included here.

A small original accounting illustration makes the distinction concrete. For an out-of-cache, 32-bit-float elementwise operation `y = x * x`, one multiplication reads one float and writes one float per element. The **logical** traffic estimate is therefore `8N` bytes and the logical intensity is `1/8` FLOP per byte. This is not a measured DRAM-traffic claim: caching, reuse, implementation, and the chosen memory level can change the actual count. A real evaluation must replace the estimate with measured or defensibly bounded traffic.

### Use roofline as a diagnostic, not a verdict

A point below the roof can reflect latency, insufficient occupancy, instruction issue, synchronization, a tail of incomplete work, or an inappropriate peak assumption. Nsight Compute warns that metric collection has overhead and may require multiple replay passes [S2]. Keep capture settings and workload scope fixed when comparing reports, and validate the absolute workload duration as well as utilization percentages.

A strong memory-bandwidth case study therefore collects all of the following:

- correctness outputs for the same input;
- device time and, separately, host time;
- actual operation and byte counters with their hierarchy level;
- achieved work rate, bandwidth, arithmetic intensity, and the chosen roof boundaries;
- clock, cache-control, replay, and sharing state; and
- repeated unprofiled measurements to check that profiling did not create the conclusion.

## 6. Statistics, tails, and distributed measurements

### Report raw observations and robust summaries

A median and median absolute deviation (MAD) are useful descriptive summaries for skewed timing data. They are not confidence intervals. Also retain the mean and standard deviation when their interpretation is clear, and report quantiles or maxima when tail behavior matters. Keep the raw per-round values so another analyst can choose a different summary.

For an A/B comparison, pair measurements from the same round and compute the ratio within each pair before summarizing. Randomizing which alternative runs first within each round reduces systematic order effects; the seed makes the order reproducible, not the timings. Repeated iterations inside one process are not automatically independent experimental replicates. If a confidence interval or significance test is used, state the sampling unit and assumptions rather than treating every iteration as an independent machine run.

Nguyen and coauthors' statistical-process-control paper motivates analyzing many performance counters across runs with control charts [S11]. That is a useful regression-monitoring idea, but a control chart does not repair a confounded benchmark or prove that a change caused a regression. The paper is cited here only for that high-level motivation; no efficacy number is repeated.

### Distributed and shared systems

For multi-GPU or multi-node execution, record per-rank timings as well as the aggregate. A barrier, a slow rank, network contention, or one straggler can determine the observed tail. Dean and Barroso's *The Tail at Scale* provides the primary conceptual motivation for attending to latency variability in large-scale services [S10]; this topic does not reuse its measurements.

At minimum, report world size, rank-to-device mapping, topology, synchronization boundaries, per-rank distributions, and the aggregation rule. Distinguish a mean across ranks from the time of the slowest rank. For traces spanning machines, record the clock-synchronization method and its error rather than assuming that timestamps are comparable. Nsight Systems' time-synchronization guidance is directly relevant [S3].

## 7. A reproducible protocol

The following checklist can be applied to a kernel change or a new benchmark:

1. **Freeze the inputs.** Record source commit/patch, build flags, dependency versions, input generator, and seed.
2. **Freeze the oracle.** Define exactness/tolerance and edge cases; run correctness before timing.
3. **Freeze the environment.** Record hardware, OS, driver, accelerator identity, clocks, power state, sharing, and background load.
4. **Build comparably.** Use the intended optimization level for both alternatives and keep launch configuration fixed unless it is the variable under test.
5. **Separate cold and warm.** Document warmup and discard warmup samples explicitly.
6. **Interleave repetitions.** Randomize or alternate A/B order within rounds and retain the order seed.
7. **Measure the right boundary.** Use host and device measurements separately where both matter; synchronize before output inspection.
8. **Keep profiling separate.** Record profiler settings, replay/cache controls, and overhead; validate conclusions against unprofiled runs.
9. **Publish raw data and summaries.** Include every round, failures, median/MAD, tails, paired ratios, and units.
10. **Repeat and bound the claim.** Repeat the protocol and state exactly which hardware, workload, and regime the conclusion covers.

A machine-readable run manifest should include at least the fields in the contract above, plus command lines, environment variables that affect execution, and a schema version. Raw samples should be retained even when a table shows only aggregates.

## 8. Original accounting example

[benchmark_accounting.py](benchmark_accounting.py) uses only the Python standard library. It compares two original list implementations of the same finite squaring operation, checks both against an explicit-loop reference, performs warmup calls (their timing samples are discarded, while their correctness checks are counted), shuffles their order within each round using a seed, and records `time.perf_counter_ns()` samples. Each timed sample includes Python dispatch, the implementation call, and output-list allocation; correctness comparison is outside the timed region. The example accepts non-empty inputs only; its repeating pattern contains negative, zero, and positive values over a full period, not necessarily in every small prefix. It prints median, unscaled MAD, extrema, and a paired ratio, or emits all samples as JSON.

Run it from this directory with:

```text
python benchmark_accounting.py
python benchmark_accounting.py --json
```

The example demonstrates accounting and experimental design on a **synchronous host-only Python workload**. It does not measure CUDA, a GPU, memory bandwidth, power, or distributed execution. Its timings are machine- and run-specific; [PROVENANCE.md](PROVENANCE.md) records the actual smoke tests and their limitations rather than presenting a universal speedup.

## 9. Reproducible case-study designs

These are designs to execute, not claimed results.

### A. Elementwise kernel

Test several shapes, dtypes, strides, and boundary values against a reference. Measure host dispatch and device-event time separately. Estimate logical bytes and operations, then compare them with profiler counters at a stated hierarchy level. Record clocks and power samples over the same interval. Repeat unprofiled A/B rounds and report whether the roofline diagnosis agrees with the measured limiter.

### B. Out-of-cache memory kernel

Use an original, explicitly specified memory-access pattern and a working set larger than the relevant cache. State the byte convention before measuring bandwidth. Compare cold and warm cache behavior, but label any non-standard or tuned variant rather than calling it a standard STREAM result. Validate outputs and repeat with cache control and replay settings held fixed.

### C. Multi-device or multi-node kernel

Record each rank's device time, host time, and tail; identify the slowest rank and the synchronization point. Use deterministic inputs and a fixed rank mapping. Align traces using a documented clock-synchronization method, then repeat the run to expose stragglers and shared-device noise. Do not report only an aggregate average.

## 10. Source map

The following are the 11 principal sources used for this topic. Full URLs, exact pins, license verification, and inspection limits are in [PROVENANCE.md](PROVENANCE.md).

| ID | Primary source | Used for |
|---|---|---|
| S1 | NVIDIA, *CUDA C++ Programming Guide*, CUDA **12.4.1** archive | asynchronous execution, events, error checking, performance and warmup guidance |
| S2 | NVIDIA, *Nsight Compute Profiling Guide*, **v2026.4.1** | metric overhead, sampling, reproducibility, clock/cache control, roofline charts |
| S3 | NVIDIA, *Nsight Systems User Guide*, **v2026.6** | focused profiling, profiling overhead, distributed time synchronization |
| S4 | NVIDIA, *NVML API Reference Guide*, version **615** | clock, power, temperature, and energy query semantics |
| S5 | Google Benchmark, commit `7a233d1c4d1525c91e81ec05b0928694b146585a` | warmup, repetitions, timer semantics, interleaving, variance guidance |
| S6 | PyTorch **v2.6.0**, commit `1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340` | benchmark timer behavior and explicit correctness-comparison APIs |
| S7 | Williams, Waterman & Patterson, *Roofline*, 2009 technical report, OSTI **1407078**, DOI `10.2172/1407078` | original roofline model reference |
| S8 | Ding, Awan & Williams, *Instruction Roofline*, online 2021; print issue 2022, DOI `10.1002/cpe.6591`, OSTI **1844927** | GPU instruction/memory-hierarchy extension |
| S9 | John D. McCalpin, STREAM **revision 5.10** source header and official reference pages | sustainable bandwidth, run rules, byte accounting, custom license conditions |
| S10 | Dean & Barroso, *The Tail at Scale*, CACM **56**(2), 74–80, 2013, DOI `10.1145/2408776.2408794` | latency-variability and tail-latency motivation |
| S11 | Nguyen et al., *Automated detection of performance regressions using statistical process control techniques*, ICPE 2012, 299–310, DOI `10.1145/2188286.2188344` | statistical process control for regression monitoring |

## Contribution rights and reuse

See [PROVENANCE.md](PROVENANCE.md) for the complete contribution-rights block, maintainer authorization for this new original research contribution, third-party license notices, exact source pins, and validation results.
