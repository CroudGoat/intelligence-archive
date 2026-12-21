# Kernel optimization and compilation

This note connects **memory movement, tile shape, compiler transformations, and quantized execution**. It is an original synthesis of twelve primary-source entries, not a collection of upstream benchmarks. Profiling and debugging are outside its scope; timing appears only in analytical models and in the discussion of autotuning. Exact versions, commit pins, license checks, searches, and verification limits are recorded in [PROVENANCE.md](PROVENANCE.md).

## 1. Memory hierarchy and roofline reasoning

A GPU kernel moves data among per-thread state, block-visible shared memory, cached global memory, and high-bandwidth device memory. The [CUDA C++ Programming Guide, version 12.8](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html#memory-hierarchy) distinguishes private local memory, block-shared memory, and global memory. Shared memory can act as a software-managed scratchpad, which is the basis of explicit tiling (S04). This is different from merely hoping that a cache will retain a tensor.

For a chosen target and memory link, let:

- \(F\) be executed floating-point operations;
- \(B\) be bytes crossing that link;
- \(P\) be an upper-bound peak compute rate in FLOP/s for the target instruction and precision;
- \(W\) be an upper bound on achievable bandwidth in byte/s for that link.

Define arithmetic intensity \(I=F/B\). A simple roofline gives

\[
T \geq \max\left(\frac{F}{P},\frac{B}{W}\right),
\qquad
P_{\mathrm{effective}} \leq \min(P, I W),
\qquad
I_{\mathrm{ridge}}=\frac{P}{W}.
\]

Below the ridge, the memory term can dominate; above it, the compute term can dominate. These are bounds only when \(P\) and \(W\) are upper bounds on the respective achievable rates; an observed sustained bandwidth gives an estimate, not a proof of a lower bound. A useful implementation must also account for synchronization, launch gaps, insufficient parallelism, cache behavior, and operations that cannot overlap.

Several qualifications matter:

1. **Name the link.** Registers-to-shared-memory, L2-to-SM, and device-HBM interactions have different bandwidths and peak compute rates. One ridge value is not universal.
2. **Count the implementation actually executed.** Recomputation adds FLOPs; workspaces and intermediate tensors add bytes. Counting only “useful” math can be appropriate for algorithm comparison, but not for a runtime bound.
3. **Use bytes, not element counts.** Element width, transaction granularity, and data layout affect \(B\).
4. **Capacity is separate from bandwidth.** A tile can have attractive intensity and still fail to fit in shared memory or registers.
5. **Precision changes both sides.** Lower-precision storage can reduce \(B\), while tensor-core support, conversion, and accumulation rules can change \(P\) and numerical error.

The original roofline paper supplies the performance-model framing (S01). The equations above are an original, simplified derivation, not a quotation from the paper.

## 2. Tiling: trading traffic for resources and parallelism

Consider \(C_{M\times N}=A_{M\times K}B_{K\times N}\), computed by output tiles of shape \(B_M\times B_N\), with reduction tiles of depth \(B_K\). Assume exact divisibility, one fetch of each input tile, and no cross-tile cache reuse. The number of input elements fetched is

\[
E_{\mathrm{in}}
=\frac{M}{B_M}\frac{N}{B_N}\frac{K}{B_K}
  (B_MB_K+B_KB_N)
=MNK\left(\frac{1}{B_N}+\frac{1}{B_M}\right).
\]

Including \(MN\) output elements and \(b\) bytes per element gives

\[
B_{\mathrm{model}}=b(E_{\mathrm{in}}+MN),\qquad
I_{\mathrm{model}}=\frac{2MNK}{B_{\mathrm{model}}}.
\]

Thus larger output tiles can improve ideal intensity, while \(B_K\) cancels from this particular traffic expression even though it strongly affects pipelining, shared-memory use, and scheduling. The CUDA guide's shared-memory matrix-multiply discussion and CUTLASS's hierarchical GEMM model provide the execution context (S04, S06).

**Worked arithmetic, not a benchmark.** For \(M=N=K=1024\), \(B_M=B_N=B_K=64\), and two-byte elements, the model gives 33,554,432 input elements and 1,048,576 output elements, hence \(B_{\mathrm{model}}=69,206,016\) bytes. With \(F=2\times1024^3\), \(I_{\mathrm{model}}\approx31.0303\) FLOP/byte. Using purely synthetic rates \(P=10^{12}\) FLOP/s and \(W=10^9\) byte/s gives a ridge of 1,000 FLOP/byte and a lower bound of \(\max(0.002147483648,0.069206016)=0.069206016\) in the corresponding synthetic time units. The memory term dominates **in this constructed example only**. The original implementation and tests are in [kernel_models.py](kernel_models.py).

Real kernels can deviate in both directions: L2 reuse can reduce HBM traffic, while tails, split reductions, and workspaces can increase it. Important tile choices include:

- **Output-tile aspect ratio.** A shape that fits the problem well can outperform a larger but poorly matched shape.
- **Reduction depth and pipelining.** More stages can hide latency but consume shared memory and registers.
- **Parallelism.** Large tiles are useful only if enough independent output tiles remain to occupy the device. Small \(M,N\) with large \(K\) may instead benefit from reduction partitioning.
- **Launch order.** Grouping related output tiles can improve last-level-cache reuse without changing the mathematical operation. Triton's matrix-multiplication tutorial discusses grouped scheduling, and CUTLASS discusses threadblock rasterization (S05, S06).
- **Reduction partitioning.** Split-\(K\) can create more work for small outputs, but partial sums require a reduction, workspace, and often another kernel. CUTLASS's v3.8 documentation explicitly describes this two-kernel arrangement (S06). Atomic reduction order can also affect floating-point reproducibility.

## 3. Fusion and recomputation

### 3.1 Elementwise fusion

For \(N\) elements and \(b\) bytes per element, consider two one-input/one-output elementwise operations. Without fusion, each operation reads and writes a tensor:

\[
B_{\mathrm{separate}}=4Nb.
\]

A fused chain reads the original input and writes only the final output:

\[
B_{\mathrm{fused}}=2Nb.
\]

The model removes one intermediate read and one intermediate write. It does **not** promise a twofold speedup: caching may already hide some traffic, and launch overhead, register pressure, and numerical reassociation can change the result. PyTorch's Inductor getting-started documentation identifies pointwise fusion as a major optimization (S08).

Keep three transformations distinct:

- **Graph fusion or folding** rewrites a computation graph. It does not necessarily imply one physical kernel.
- **Kernel fusion** evaluates compatible operations together, often keeping an intermediate in registers or on-chip memory.
- **Algorithmic fusion/recomputation** changes what is stored and recomputed to reduce memory traffic, sometimes at the cost of extra math.

### 3.2 Tiled attention and online softmax

FlashAttention shows how tiling and recomputation can avoid materializing the full sequence-by-sequence attention matrix (S02). For a row partitioned into blocks, define for block \(j\):

\[
m_j=\max_i x_{j,i},\qquad
z_j=\sum_i e^{x_{j,i}-m_j},\qquad
a_j=\sum_i e^{x_{j,i}-m_j}v_{j,i}.
\]

To combine an old block summary \((m_a,z_a,a_a)\) with a new one \((m_b,z_b,a_b)\), choose \(m=\max(m_a,m_b)\) and rescale both sides:

\[
\alpha_a=e^{m_a-m},\quad \alpha_b=e^{m_b-m},
\]
\[
z=\alpha_a z_a+\alpha_b z_b,\qquad
a=\alpha_a a_a+\alpha_b a_b.
\]

The final normalized output is \(a/z\). In real arithmetic this preserves the result; finite-precision execution still needs careful accumulation and scaling. The running maximum keeps exponentials bounded, while the running normalizer and output accumulator avoid storing every attention score. The accompanying [kernel_models.py](kernel_models.py) tests only the finite, non-empty `(m,z)` merge against direct statistics on large positive and negative values and verifies rejection of non-finite inputs. It does not test the output accumulator `a`, masks, or all-masked rows.

The backward pass can recompute attention tiles instead of storing them. That exchanges memory capacity and HBM traffic for additional computation; it is not automatically faster. FlashAttention-2 adds a different lesson: parallelism and work partitioning can matter as much as the tile algorithm (S03). Splitting independent output rows across warps can avoid partial-sum communication, whereas split-\(K\) work may require shared-memory reduction or cross-block communication. More parallelism can improve occupancy, but atomics, synchronization, and reduction order introduce their own costs.

## 4. Vectorization, layouts, and pipelining

Vector instructions move several values per instruction, but they do not change the mathematical \(F/B\) model by themselves. Their value comes from reducing instruction overhead while preserving useful memory transactions. Alignment, contiguity, tails, and register use determine whether that opportunity is real.

The CUDA 12.8 guide's vector-type table specifies, for example, **16-byte alignment for `float4`** (S04). This is a versioned type property, not a universal guarantee that every vectorized kernel is faster. A practical checklist is:

- prove that addresses and strides satisfy the required alignment;
- handle remainders without out-of-bounds accesses;
- keep consecutive threads' accesses coalesced and layouts compatible with the data path;
- avoid spending registers on vectors that reduce occupancy too far;
- verify that packed or quantized values are actually supported by the intended instruction path.

Shared-memory layout is equally important. The CUDA guide explains that addresses mapping to the same memory bank can serialize a request (S04). CUTLASS instead describes conflict-free shared-memory layouts, register reuse, and hierarchical tiles from threadblock to matrix instruction (S06). Padding or swizzling can therefore matter independently of HBM traffic.

Software pipelining overlaps a future load with current computation. Double buffering can hide latency, but it consumes additional storage and requires correct producer/consumer synchronization. CUTLASS's asynchronous-pipeline documentation makes those dependencies explicit (S06). The trade is not “more stages are better”; it is **latency hiding versus storage, occupancy, and implementation complexity**.

## 5. Compilation workflows and kernel selection

No single workflow is the default optimum. Selection should start from operator support, layout, shape regime, numerical requirements, and maintenance cost.

| Approach | Best fit | Principal costs and checks |
|---|---|---|
| Vendor library or CUTLASS C++ | Standard GEMM and specialized layouts/epilogues | Template or library complexity; target architecture, accumulator type, workspace, and support matrix |
| Triton | Block-oriented custom kernels, fused reductions, attention, and rapid experimentation | DSL constraints, tile/autotune search, compilation resources, backend differences |
| CUDA through a PyTorch C++ extension | Custom CUDA logic with host-side tensor integration | Native toolchain, ABI compatibility, bindings, build-cache hygiene, and backward implementation |
| `torch.compile` / Inductor | Pointwise chains and graphs already expressible by the compiler | Guards and graph breaks, unsupported ops, generated-code validity, dynamic-shape recompilation |
| Graph runtime optimizations | Semantics-preserving preprocessing and provider-specific fusion | Provider/kernel support, target-specific offline artifacts, and quantization semantics |

### 5.1 Triton workflow

At the pinned Triton v3.9.0 sources, the tutorials separate host-side tensor/grid management from block-level device computation. The matrix-multiplication tutorial covers tiled dot products, pointer strides, L2-aware scheduling, and autotuning; the softmax tutorial covers a fused row reduction; the attention tutorial combines tiling with configuration pruning (S05). These are workflow references, not code vendored into this note.

A sound implementation sequence is:

1. establish a reference implementation and edge cases;
2. choose the output tile, reduction tile, and parallel decomposition;
3. use masks or predication for irregular boundaries where required;
4. compile and check resource validity before interpreting speed;
5. tune only performance-relevant configurations;
6. compare against the reference on tails, extreme values, and backward passes when applicable.

Some Triton tutorials use power-of-two blocks and masked loads. That is an implementation constraint to respect, not a reason to pad every problem indiscriminately: padding can change traffic and tail efficiency.

### 5.2 CUDA and C++ extension workflow

PyTorch 2.7's `torch.utils.cpp_extension` source documents two JIT entry points: `load` for source files and `load_inline` for string sources (S07). At that pin, the workflow emits a Ninja build, compiles a dynamic library, and imports it. C++ and CUDA sources are compiled separately and linked; Python bindings for a CUDA operation should be exposed through a C++ wrapper rather than assumed to be generated directly from `.cu` source.

Practical requirements follow from the same source:

- install a compatible host compiler and, for CUDA, the matching toolkit;
- use an explicit build directory when reproducibility matters, and account for source/flag changes that trigger rebuilds;
- do not bypass compiler or CUDA-version compatibility checks without understanding the ABI risk;
- treat generated native code as executable, trusted input;
- provide a backward implementation or a custom autograd function when training requires gradients. PyTorch's extension guide recommends custom autograd functions for non-PyTorch computations that must join the autograd graph (S07).

No extension was built for this note. These are source-documented workflow requirements, not test results.

### 5.3 Compiler-generated kernels

PyTorch 2.7's Dynamo documentation describes capture of Python operations into FX graphs with guards; unsupported or data-dependent execution can cause graph breaks (S08). Inductor can then generate Triton GPU kernels or C++ CPU code, and its graph-transformation documentation includes many-to-one fusion passes. The practical question is therefore not only “did compilation run?” but **which subgraphs were captured, which kernels were selected, and whether guards later forced recapture**.

### 5.4 Runtime graph and kernel selection

ONNX Runtime distinguishes basic, semantics-preserving graph rewrites from extended, provider-specific fusions. Its documentation also warns that an offline optimized graph must be used with compatible execution-provider, optimization, and hardware settings (S09). The v1.20.1 operator-kernel document provides an opset/data-type/provider support matrix (S10). This is the appropriate place to check kernel selection: a mathematically valid Q/DQ graph is not necessarily supported by every runtime or accelerator.

A useful selection heuristic is to prefer a library kernel when its layout and numerical contract fit, use a compiler when the graph is within its supported subset, and hand-write a kernel when fusion, layout, or quantization requirements exceed those contracts. The heuristic must be revisited for small or irregular shapes, where launch and tail costs can outweigh a theoretically faster kernel.

## 6. Autotuning without overfitting

A useful autotuner searches tile sizes, warp counts, pipeline stages, reduction partitions, scheduling policies, and sometimes vector widths. Each candidate changes more than a single performance knob: it can alter validity, occupancy, memory use, and numerical reduction order.

The pinned Triton v3.9.0 autotuner shows why cache identity matters. Its in-memory tuning key includes the configured tuning-key arguments and dtypes; when disk caching is used, its cache key also incorporates backend and environment information (S05). Consequently:

- include every performance-relevant shape, dtype, layout, device, backend, and compiler option in the key;
- prune candidates that cannot fit the problem or target resources;
- distinguish compile/resource failure from a genuinely slow valid candidate;
- warm up and repeat measurements, and retain a distribution rather than trusting one timing;
- keep compilation/benchmark cost separate from steady-state kernel cost;
- validate the selected configuration on held-out shapes and on the exact deployment target.

Autotuning trades engineering time and compile/benchmark overhead for target-specific performance. A cached winner is not portable evidence across GPUs, libraries, or input distributions.

## 7. Fused and quantization-aware kernels

### 7.1 Q/DQ semantics and graph representations

ONNX v1.16.0, operator-set version 21, specifies linear quantization as

\[
q=\operatorname{saturate}\left(\operatorname{round}_{\mathrm{nearest\ even}}
  \left(\frac{x}{s}\right)+z\right),
\qquad
\hat{x}=(q-z)s,
\]

with scale and zero-point shape determining quantization granularity (S11). Saturation, signedness, per-axis versus blocked scales, and output types are semantic requirements, not implementation details to improvise.

ONNX Runtime describes two representations (S09):

- **QOperator:** quantized operators encapsulate the quantized computation.
- **QDQ:** quantize/dequantize nodes surround otherwise conventional operators.

The runtime documentation lists QAT-exported models among QDQ inputs. QAT and PTQ should not be conflated: QAT adapts a model while simulating quantization during training; SmoothQuant is a training-free, calibration-based transformation. A QDQ graph can also be rewritten or fused, but only when the resulting kernel preserves the required semantics.

### 7.2 Fusing dequantization into matrix multiplication

A quantized GEMM can consume \(q_A,q_B\) directly and apply scales inside the kernel instead of materializing full-precision operands. Conceptually,

\[
Y_{mn}\approx\sum_k
 s^A_{mk}(q^A_{mk}-z^A_{mk})\;
 s^B_{kn}(q^B_{kn}-z^B_{kn}).
\]

When scales are constant over a reduction slice or factor by output channel, parts of this expression can be moved outside the dot product or precomputed. That opportunity disappears or becomes more expensive when scales vary per element, token, or block in an incompatible layout.

A fused implementation must explicitly choose accumulation width, zero-point handling, saturation points, scale application order, and output precision. Lower storage width reduces bytes in the roofline model, but conversion overhead or weaker kernel support can offset the benefit. The correct evaluation is **quality plus achieved throughput**, not bit width alone.

### 7.3 SmoothQuant as an algebraic fusion opportunity

SmoothQuant uses an exactly equivalent real-arithmetic transformation before quantization (S12):

\[
Y=\left(X\,\operatorname{diag}(s)^{-1}\right)
  \left(\operatorname{diag}(s)W\right)=XW.
\]

Its calibration-based channel rule is

\[
s_j=\frac{\max|X_j|^\alpha}{\max|W_j|^{1-\alpha}}.
\]

The exponent \(\alpha\) controls the calibration tradeoff between activation and weight ranges. Its effect on quantization difficulty depends on the range/error model and the chosen α convention; do not infer a universal direction from the equation alone. The transformation is exact **before** independent quantization introduces error; it is not a lossless quantized operator.

When the scale can be folded into a preceding layer offline, no additional runtime scaling kernel is needed. Residual or otherwise unsuitable producers may require an explicit scaling operation. This is a practical example of algebraic fusion: remove a data-movement step by changing where a mathematically neutral transformation is applied, then validate calibration and accuracy end to end.

## 8. Practical tradeoff summary

| Optimization | Mechanism | Main countervailing cost | Required guard |
|---|---|---|---|
| Larger output tiles | Fewer ideal input fetches | Less parallelism, more registers/shared memory, worse tails | Check intensity, occupancy, and capacity together |
| Elementwise/graph fusion | Removes intermediate traffic and possibly launches | Register pressure and compiler/numerical limits | Inspect selected kernels and compare numerics |
| Attention tiling/recomputation | Avoids full score-matrix storage/traffic | Extra math and complex backward logic | Test masks, extremes, and gradients |
| Vectorization | Fewer instructions for the same values | Alignment, tails, layout, occupancy | Prove address and transaction requirements |
| Split-\(K\) | Adds parallelism for reduction-heavy shapes | Workspace, reduction kernel, synchronization, reduction order | Include all extra work in the model |
| Pipelining | Hides memory latency | Storage and producer/consumer complexity | Validate barriers and resource limits |
| Autotuning | Finds target-specific configurations | Compile/benchmark cost and overfitting | Complete cache keys and held-out validation |
| Quantization | Reduces storage and may enable lower-precision math | Error, conversion, accumulation, and support constraints | Evaluate quality and throughput end to end |
| Offline graph optimization | Avoids repeated startup rewrites | Target mismatch and stale artifacts | Match provider, options, and hardware exactly |

## 9. Evaluation questions

1. What are \(F\), \(B\), \(P\), and \(W\) for the **specific memory link**, and which term dominates the roofline bound?
2. Does the proposed tile improve intensity enough to offset occupancy loss, resource pressure, and boundary waste?
3. Does fusion remove actual HBM traffic, or merely reduce launch count while caching already hid the intermediate?
4. Does the online-softmax merge preserve the running maximum and normalizer for finite, non-empty blocks, and are masks, the output accumulator, and non-finite cases handled separately in the actual kernel?
5. Is recomputation worth its extra FLOPs under the actual memory and latency constraints?
6. Does split-\(K\) remain beneficial after workspace, reduction kernels, synchronization, and reproducibility costs are included?
7. Are vector addresses aligned, tails bounded, layouts coalesced, and shared-memory banks conflict-free?
8. Does the autotuning key cover every performance-relevant property, and are failed or overfitted configurations excluded?
9. Which execution provider and concrete kernel will execute each QOperator or QDQ node?
10. Do scale granularity, zero points, accumulation width, and saturation survive any dequantization fusion?
11. Is SmoothQuant's scale folding exact before quantization, and how do calibration data and residual branches affect the result?
12. Did lower-precision storage reduce bytes without reducing useful throughput or exceeding an error budget?
13. Does an offline optimized graph match the deployment provider, optimization level, and hardware?
14. Which correctness tests cover irregular shapes, extreme values, backward passes, and quantization adversarial cases?
15. Are compilation time, native-code maintenance, and toolchain complexity justified by the expected benefit?
16. Which numerical claims are measured here, which are attributed upstream claims, and which are only analytical derivations?

## 10. Evidence and reproducibility boundary

No GPU kernel, compiler toolchain, quantized model, or upstream benchmark was run for this note. The only executed example is the original standard-library arithmetic/test file [kernel_models.py](kernel_models.py). Its hypothetical rates are explicitly synthetic; they are not hardware specifications or measured performance.

The source pins are independent references, not a claim that a particular PyTorch, Triton, CUDA, ONNX Runtime, and ONNX combination was built or tested together. The ONNX Runtime documentation branch is pinned separately from the v1.20.1 release tree. The Roofline full-text retrieval was blocked, so that entry relies on its OSTI bibliographic record/abstract and DOI metadata; this limitation is explicit in [PROVENANCE.md](PROVENANCE.md).

## Source register

| ID | Primary source and version |
|---|---|
| S01 | Williams, Waterman, and Patterson, **Roofline: an insightful visual performance model for multicore architectures**, CACM 52(4), 2009; [OSTI record](https://www.osti.gov/biblio/1407073), [DOI](https://doi.org/10.1145/1498765.1498785). |
| S02 | Dao et al., **FlashAttention**, [arXiv:2205.14135v2 abstract](https://arxiv.org/abs/2205.14135v2) and [versioned HTML](https://arxiv.org/html/2205.14135v2). |
| S03 | Dao, **FlashAttention-2**, [arXiv:2307.08691v1 abstract](https://arxiv.org/abs/2307.08691v1) and [versioned HTML](https://arxiv.org/html/2307.08691v1). |
| S04 | NVIDIA, **CUDA C++ Programming Guide 12.8**, [archived official HTML](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-programming-guide/index.html). |
| S05 | Triton **v3.9.0**, commit `b7ddcf86c095de79527ba3098503e73158bb94bd`; [tutorials and autotuner at that commit](https://github.com/triton-lang/triton/tree/b7ddcf86c095de79527ba3098503e73158bb94bd). |
| S06 | NVIDIA CUTLASS **v3.8.0**, commit `afa1772203677c5118fcd82537a9c8fefbcc7008`; [GEMM and pipeline documentation at that commit](https://github.com/NVIDIA/cutlass/tree/afa1772203677c5118fcd82537a9c8fefbcc7008/media/docs). |
| S07 | PyTorch **v2.7.0**, commit `134179474539648ba7dee1317959529fbd0e7f89`; [`cpp_extension.py`](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/torch/utils/cpp_extension.py) and [extension guide](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/notes/extending.rst). |
| S08 | PyTorch **v2.7.0**, same commit as S07; [compiler getting started](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/torch.compiler_get_started.rst), [Dynamo overview](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/torch.compiler_dynamo_overview.rst), and [graph transformations](https://github.com/pytorch/pytorch/blob/134179474539648ba7dee1317959529fbd0e7f89/docs/source/torch.compiler_transformations.rst). |
| S09 | ONNX Runtime documentation, commit `e3d000e3fe1b113c4153e6250dd605c2d03da3f0`; [quantization](https://github.com/microsoft/onnxruntime/blob/e3d000e3fe1b113c4153e6250dd605c2d03da3f0/docs/performance/model-optimizations/quantization.md) and [graph optimizations](https://github.com/microsoft/onnxruntime/blob/e3d000e3fe1b113c4153e6250dd605c2d03da3f0/docs/performance/model-optimizations/graph-optimizations.md). |
| S10 | ONNX Runtime **v1.20.1**, commit `5c1b7ccbff7e5141c1da7a9d963d660e5741c319`; [generated operator-kernel support document](https://github.com/microsoft/onnxruntime/blob/5c1b7ccbff7e5141c1da7a9d963d660e5741c319/docs/OperatorKernels.md). |
| S11 | ONNX **v1.16.0**, commit `990217f043af7222348ca8f0301e17fa7b841781`; [operator specifications](https://github.com/onnx/onnx/blob/990217f043af7222348ca8f0301e17fa7b841781/docs/Operators.md), including QuantizeLinear and DequantizeLinear at operator-set version 21. |
| S12 | Xiao et al., **SmoothQuant**, [arXiv:2211.10438v7 abstract](https://arxiv.org/abs/2211.10438v7) and [versioned HTML](https://arxiv.org/html/2211.10438v7). |

## Contribution rights and reuse

See [PROVENANCE.md](PROVENANCE.md) for the complete contribution-rights block, maintainer authorization for this new original research contribution, third-party license notices, exact source pins, and validation results.
