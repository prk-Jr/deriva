# Bibliography

Sources behind the course, with what each is useful for. Entries are added as lessons draw on them.

## Floating-point arithmetic (Part I)

- **David Goldberg (1991). "What Every Computer Scientist Should Know About Floating-Point Arithmetic."** *ACM Computing Surveys* 23(1), 5–48. [DOI](https://doi.org/10.1145/103162.103163). The classic introduction to rounding, cancellation and IEEE arithmetic. Background for [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer) and [Floating-Point Precision](/course/theory/07-floating-point-precision).
- **IEEE Std 754-2019. *IEEE Standard for Floating-Point Arithmetic.*** [IEEE standard record](https://standards.ieee.org/ieee/754/6210/). The standard specifies the binary64 format, NaNs, infinities and rounding. Rust calls the binary64 type [`f64`](https://doc.rust-lang.org/std/primitive.f64.html).
- **Nicholas J. Higham (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd edition.** SIAM. [DOI](https://doi.org/10.1137/1.9780898718027). Chapters 1 and 2 introduce rounding, error analysis and cancellation.

## Rust (Part I onward)

- **Steve Klabnik, Carol Nichols and Chris Krycho, with contributions from the Rust community. *The Rust Programming Language*.** Free online at [doc.rust-lang.org/book](https://doc.rust-lang.org/book/). Chapters on closures, traits, generics, error handling and testing complement [Rust Building Blocks](/course/theory/08-rust-building-blocks).
- **The Rust Reference and standard library documentation** at [doc.rust-lang.org](https://doc.rust-lang.org/). Authoritative details of `f64`, `Fn` traits and `Result`.

## Optimization (Part I)

- **H. H. Rosenbrock (1960). "An Automatic Method for Finding the Greatest or Least Value of a Function."** *The Computer Journal* 3(3), 175–184. [DOI](https://doi.org/10.1093/comjnl/3.3.175). Rosenbrock used the test function that bears his name in this paper. Deriva uses it in [Gradient Descent](/course/implementation/03-gradient-descent).

## Automatic differentiation (Part II)

- **Atılım Güneş Baydin, Barak A. Pearlmutter, Alexey Andreyevich Radul and Jeffrey Mark Siskind (2018). "Automatic Differentiation in Machine Learning: a Survey."** *Journal of Machine Learning Research* 18(153), 1–43. [Journal article](https://www.jmlr.org/papers/v18/17-468.html). Forward and reverse mode, and how they compare with numerical and symbolic differentiation.
- **Andrej Karpathy. *micrograd*.** [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd). A tiny scalar autograd engine; the teaching style that inspired Deriva's approach.

## Part II sources

Publication details checked against DOI records.

- **R. E. Wengert (1964). "A simple automatic derivative evaluation program."** *Communications of the ACM* 7(8), 463–464. [DOI](https://doi.org/10.1145/355586.364791). The evaluation trace.
- **A. B. Kahn (1962). "Topological sorting of large networks."** *Communications of the ACM* 5(11), 558–562. [DOI](https://doi.org/10.1145/368996.369025).
- **D. E. Rumelhart, G. E. Hinton and R. J. Williams (1986). "Learning representations by back-propagating errors."** *Nature* 323(6088), 533–536. [DOI](https://doi.org/10.1038/323533a0).
- **A. Griewank and A. Walther (2008). *Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation*, 2nd edition.** SIAM. [DOI](https://doi.org/10.1137/1.9780898717761). Background reference on automatic differentiation.

## Part III sources

- **William Kahan (1965). "Pracniques: Further remarks on reducing truncation errors."** *Communications of the ACM* 8(1), 40. [DOI](https://doi.org/10.1145/363707.363723). Compensated summation.
- **Nicholas J. Higham (1993). "The Accuracy of Floating Point Summation."** *SIAM Journal on Scientific Computing* 14(4), 783–799. [DOI](https://doi.org/10.1137/0914050). Error bounds for summation methods.
- **Volker Strassen (1969). "Gaussian Elimination is not Optimal."** *Numerische Mathematik* 13(4), 354–356. [DOI](https://doi.org/10.1007/BF02165411). Matrix multiplication below cubic cost.
- **Charles R. Harris et al. (2020). "Array programming with NumPy."** *Nature* 585(7825), 357–362. [DOI](https://doi.org/10.1038/s41586-020-2649-2). Shapes, strides, views and broadcasting in practice.

## Part IV sources

Original papers and official documentation for Part IV.

- **Xavier Glorot and Yoshua Bengio (2010). "Understanding the difficulty of training deep feedforward neural networks."** *Proceedings of AISTATS*, PMLR 9, 249–256. [Publisher record](https://proceedings.mlr.press/v9/glorot10a.html), [paper](https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf), equation 16. The original normalized sampler is uniform; [our initialization lesson](/course/part-4/theory/09-weight-initialization#xavier-he) uses a normal variant with the same variance.
- **Kaiming He, Xiangyu Zhang, Shaoqing Ren and Jian Sun (2015). "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification."** [Author paper](https://arxiv.org/pdf/1502.01852), section 2.2. Checked the fan-in normal scale and the role of ReLU's second moment. Our course does not reproduce or generalize the paper's benchmark claims.
- **Diederik P. Kingma and Jimmy Ba. "Adam: A Method for Stochastic Optimization."** [Paper](https://arxiv.org/pdf/1412.6980), Algorithm 1; [author record](https://arxiv.org/abs/1412.6980) identifies the initial 2014 submission and ICLR 2015 publication. Source for [Adam's recurrences and bias correction](/course/part-4/theory/06-optimizers#adam), not a guarantee that Adam converges on arbitrary networks.
- **Sebastiano Vigna. Fixed-increment SplitMix reference implementation.** [Source code](https://prng.di.unimi.it/splitmix.c). Checked the state increment, mixing constants and shifts against the generator used in [initialization](/course/part-4/theory/09-weight-initialization#randomness). Its source explains the relation to Java's SplittableRandom; our finite-bit sampling limitations are stated separately.
- **The Rust Programming Language. "Using Trait Objects to Abstract over Shared Behavior."** [Official chapter](https://doc.rust-lang.org/book/ch18-02-trait-objects.html). Background for [boxed heterogeneous layer sequences](/course/part-4/theory/04-layers-and-networks#rust-layers).

## Part V sources

The Rayon and Criterion references use the versions pinned in the lessons. The Rust documentation describes language and library behavior. The course replay checks that the lesson code runs with the recorded toolchain.

- **Rust standard library: scoped threads and joining.** [scope](https://doc.rust-lang.org/std/thread/fn.scope.html), sections Panics and Lifetimes; [JoinHandle::join](https://doc.rust-lang.org/std/thread/struct.JoinHandle.html#method.join). Checked bounded borrowing, automatic joins, unwinding panic propagation and completion visibility. Supports [scoped threads](/course/part-5/theory/02-cores-and-threads#scoped-threads).
- **Rust standard library: sharing and synchronization.** [Arc, Thread Safety](https://doc.rust-lang.org/std/sync/struct.Arc.html#thread-safety); [Sync](https://doc.rust-lang.org/std/marker/trait.Sync.html); [Mutex, Poisoning](https://doc.rust-lang.org/std/sync/struct.Mutex.html#poisoning); [atomic Ordering](https://doc.rust-lang.org/std/sync/atomic/enum.Ordering.html). Checked the difference between reference-count safety and contained-data safety, the `&T: Send` relationship, guard/poisoning semantics and ordering variants. Supports [thread safety](/course/part-5/theory/02-cores-and-threads#thread-safety) and [synchronization](/course/part-5/theory/09-synchronization).
- **Rust standard library: numeric test and measurement helpers.** [f64::to_bits](https://doc.rust-lang.org/std/primitive.f64.html#method.to_bits), [catch_unwind](https://doc.rust-lang.org/std/panic/fn.catch_unwind.html), [black_box](https://doc.rust-lang.org/std/hint/fn.black_box.html). Checked representation conversion, unwind-only capture and best-effort optimizer hints. Supports [test primitives](/course/part-5/theory/01-how-a-cpu-works#test-primitives) and [benchmark boundaries](/workshop/benchmarking#criterion).
- **Rayon 1.12.0 API documentation.** [IndexedParallelIterator](https://docs.rs/rayon/1.12.0/rayon/iter/trait.IndexedParallelIterator.html), including positional splitting and `with_min_len`; [ParallelIterator::map_init](https://docs.rs/rayon/1.12.0/rayon/iter/trait.ParallelIterator.html#method.map_init), including per-job initialized state and reduction caveats; [ThreadPoolBuilder](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPoolBuilder.html); [ThreadPool::install](https://docs.rs/rayon/1.12.0/rayon/struct.ThreadPool.html#method.install). Checked the APIs and their limits rather than assuming a fixed task-to-worker assignment. Supports [Rayon](/course/part-5/theory/10-rayon).
- **Criterion.rs 0.7.0 API and official guide.** [Crate](https://docs.rs/criterion/0.7.0/criterion/), [Criterion configuration](https://docs.rs/criterion/0.7.0/criterion/struct.Criterion.html), [analysis process](https://bheisler.github.io/criterion.rs/book/analysis.html), [timing loops](https://bheisler.github.io/criterion.rs/book/user_guide/timing_loops.html), [advanced configuration](https://bheisler.github.io/criterion.rs/book/user_guide/advanced_configuration.html), [throughput with inputs](https://bheisler.github.io/criterion.rs/book/user_guide/benchmarking_with_inputs.html). Checked warm-up, samples/iteration batching, confidence configuration, destruction/setup boundaries and declared throughput. Supports [Benchmarking](/workshop/benchmarking).
- **LLVM project. Auto-Vectorization in LLVM.** [Official guide](https://llvm.org/docs/Vectorizers.html), loop/SLP vectorizers, reductions and cost-model discussions. Checked that legality, floating-point grouping and cost decisions constrain vectorization; the course makes no assembly claim for its scalar source. Supports [SIMD](/course/part-5/theory/05-simd#auto-vectorization).
- **Netlib BLAS specification.** [BLAS overview](https://netlib.org/blas/), three operation levels; [DGEMM reference source specification](https://netlib.org/blas/dgemm.f), Purpose and Arguments. Checked the acronym, operation families, double-precision GEMM contract, transpose flags and leading dimensions. Supports [BLAS](/course/part-5/theory/11-blas#blas-levels); no native library is linked by this milestone.
- **Intel. Intel 64 and IA-32 Architectures Software Developer Manuals.** [Official manual catalogue](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html), architecture/programming environment versus instruction and optimization manuals. Checked catalogue scope; it is background for [CPU instruction terminology](/course/part-5/theory/01-how-a-cpu-works#instructions), not evidence of a specific Apple processor's cache sizes, timing or SIMD behavior.

The implementation author checked the published manifests with `cargo info` and the registry. Rayon 1.12.0 was published on 2026-04-14 and Criterion 0.7.0 on 2025-07-25. Both declared Rust 1.80 and were unyanked when checked. The theory author independently checked the API documentation for the same versions. [Rayon registry entry](https://crates.io/crates/rayon/1.12.0) · [Criterion registry entry](https://crates.io/crates/criterion/0.7.0)

- **Rust Reference: Function pointer types.** [Official reference](https://doc.rust-lang.org/reference/types/function-pointer.html), Introduction and Coercion, checked 2026-11-30. Defines the `fn` pointer representation and coercions from function items and noncapturing non-async closures; supports the [benchmark callable explanation](/workshop/benchmarking#criterion).

## Part VI sources

Primary sources checked for the Part VI additions on 2026-11-30.

- **W3C GPU for the Web Working Group. WebGPU Shading Language.** Checked [floating-point evaluation](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#floating-point-evaluation), [uniformity](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#uniformity) and [synchronization built-ins](https://www.w3.org/TR/2026/CRD-WGSL-20261128/#sync-builtin-functions). These define the relevant language guarantees, while Metal probe outputs are local observations.
- **W3C GPU for the Web Working Group. WebGPU.** Checked [programming model](https://www.w3.org/TR/2026/CRD-webgpu-20261116/#programming-model) and [timestamp queries](https://www.w3.org/TR/2026/CRD-webgpu-20261116/#timestamp-query). Native timestamp conversion is defined separately by wgpu.
- **wgpu 30.0.2 Rust API documentation.** Checked the [crate and feature flags](https://docs.rs/wgpu/30.0.2/wgpu/), [buffer access and mapping](https://docs.rs/wgpu/30.0.2/wgpu/struct.Buffer.html#mapping-buffers), and [queue writes and timestamp period](https://docs.rs/wgpu/30.0.2/wgpu/struct.Queue.html). Supports the host execution, synchronization and native timestamp descriptions.
- **pollster 1.0.1 Rust API documentation.** Checked [future polling and runtime limitations](https://docs.rs/pollster/1.0.1/pollster/).
- **Apple Metal documentation.** Checked [Calculating threadgroup and grid sizes](https://developer.apple.com/documentation/metal/calculating-threadgroup-and-grid-sizes) and [Choosing a resource storage mode for Apple GPUs](https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus). Apple execution grouping and unified memory are background for the measured platform.
- **Rust language and standard-library documentation.** Checked [numeric casts](https://doc.rust-lang.org/reference/expressions/operator-expr.html#numeric-cast), [mpsc channel](https://doc.rust-lang.org/std/sync/mpsc/fn.channel.html), [Barrier](https://doc.rust-lang.org/std/sync/struct.Barrier.html) and [Instant](https://doc.rust-lang.org/std/time/struct.Instant.html). Supports input narrowing, map-result delivery, concurrent readback tests and wall-clock timing.

- **wgpu 30.0.2 Rust API documentation (portability, checked 2026-12-26).** Checked the [feature flags](https://docs.rs/wgpu/30.0.2/wgpu/#feature-flags) (`metal` on macOS and iOS, `vulkan` on Windows, Linux and Android, `dx12` on Windows), [`Backends`](https://docs.rs/wgpu/30.0.2/wgpu/struct.Backends.html), [`PowerPreference`](https://docs.rs/wgpu/30.0.2/wgpu/enum.PowerPreference.html) and [`DeviceType`](https://docs.rs/wgpu/30.0.2/wgpu/enum.DeviceType.html). The adapter ordering and the hiding of non-conformant Vulkan drivers were read in the wgpu 30.0.2 source.
- **Khronos Group. Conformant Products (Vulkan).** [Conformant products](https://www.khronos.org/conformance/adopters/conformant-products) lists Mesa lavapipe 22.1.2 as conformant for Vulkan 1.3. The course's Linux CI job uses lavapipe to run the GPU tests on the CPU.

## Part VII sources

- **Rust Reference.** [Associated types](https://doc.rust-lang.org/reference/items/associated-items.html#associated-types). Checked the language rule permitting a trait implementation to supply the concrete type.
- **Rust standard library.** [Thread-local storage macro](https://doc.rust-lang.org/std/macro.thread_local.html), [Drop](https://doc.rust-lang.org/std/ops/trait.Drop.html), and [Option::take](https://doc.rust-lang.org/std/option/enum.Option.html#method.take). Checked the primitives used for scoped CPU selection and last-use release.
- **Rust standard library.** [f64::mul_add](https://doc.rust-lang.org/std/primitive.f64.html#method.mul_add) and [f64 byte conversion](https://doc.rust-lang.org/std/primitive.f64.html#method.to_le_bytes). Checked the one-rounding rule for FMA and the representation used to save model weights.
- **W3C GPU for the Web Working Group. WebGPU Shading Language.** [Floating-point evaluation](https://www.w3.org/TR/WGSL/#floating-point-evaluation). Checked the finite-math rules motivating validation on the host. The Part VII hardware checks measure the approved Metal path separately.

## Part VIII sources

- Williams, S., Waterman, A., and Patterson, D. (2008). Roofline: An Insightful Visual Performance Model for Floating-Point Programs and Multicore Architectures. [UC Berkeley Technical Report UCB/EECS-2008-134, section 3](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/Archive/EECS-2008-134.pdf#page=3). Model assumptions and the distinction between hardware bounds and measured kernel performance.
- Hoefler, T., and Belli, R. (2015). Scientific Benchmarking of Parallel Computing Systems. [SC '15 author manuscript](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf). Sections 2–4 motivate preserving the baseline quantities, units, measurement conditions, variation and analysis.
- Rust project. [Instant](https://doc.rust-lang.org/std/time/struct.Instant.html) and [Cargo build options](https://doc.rust-lang.org/cargo/commands/cargo-build.html#manifest-options). Host clock semantics and locked dependency resolution.
- **JAX authors. The Autodiff Cookbook.** [Hessian-vector products and differentiation modes](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html). Checked the gradient-of-a-dot-product and forward-over-reverse formulations for smooth scalar functions.
- **Netlib Templates.** [Compressed Row Storage](https://netlib.org/linalg/html_templates/node91.html). Checked the layout of values, column indexes and the terminal row pointer.
- **ONNX operators.** [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html) and [DequantizeLinear](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html). Checked rounding of the scaled input, integer saturation and reconstruction with scale and zero point.
- **MLIR documentation.** [Language Reference](https://mlir.llvm.org/docs/LangRef/) and [Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/). Checked the operation and dialect model and the definition of conversion to a target's legal operations.
- **NVIDIA NCCL.** [Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html). Checked sum all-reduce's input and output semantics and participating ranks' buffer requirements.
- **R. A. Fisher (1936). *Iris* [Dataset].** UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C56C76). Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), as stated on the [dataset page](https://archive.ics.uci.edu/dataset/53/iris). The capstone prints `iris.data` from the repository's download unchanged, as `crates/deriva-engine/data/iris.csv`. Used in [Capstone: Iris Classifier](/course/part-8/implementation-experiments/iris-capstone) and [Evaluating on Held-Out Data](/course/part-8/research-foundations/held-out-evaluation).
- **R. A. Fisher (1936). "The use of multiple measurements in taxonomic problems."** *Annals of Eugenics* 7(2), 179–188. [DOI](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x). The paper that published the measurements; checked against its Crossref record. The repository notes that its rows 35 and 38 differ from this paper's table.
- **PyTorch 2.15 documentation.** [DistributedDataParallel](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html). Checked gradient synchronization, the caller's input-partitioning responsibility and gradient bucketing.

## Part IX sources

- **Chellapilla, K., Puri, S., and Simard, P. (2006). "High Performance Convolutional Neural Networks for Document Processing."** Tenth International Workshop on Frontiers in Handwriting Recognition. [HAL inria-00112631](https://inria.hal.science/inria-00112631). Lays out patches as matrix rows and columns (im2col) so that convolution uses matrix multiplication. Cited in [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication#linear).
- **LeCun, Y., Bottou, L., Bengio, Y., and Haffner, P. (1998). "Gradient-based learning applied to document recognition."** *Proceedings of the IEEE* 86(11), 2278–2324. [DOI](https://doi.org/10.1109/5.726791). Convolutional networks with local windows, shared weights and subsampling, trained by gradient descent. Cited in [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#history).
- **Lin, M., Chen, Q., and Yan, S. (2013). "Network In Network."** [arXiv:1312.4400](https://arxiv.org/abs/1312.4400). Proposes global average pooling in place of dense layers at the end of a convolutional classifier. Cited in [Pooling and CNN Architecture](/course/part-9/theory/06-pooling-and-cnn-architecture#global-pooling).
- **Mathieu, M., Henaff, M., and LeCun, Y. (2013). "Fast Training of Convolutional Networks through FFTs."** [arXiv:1312.5851](https://arxiv.org/abs/1312.5851). Convolution via the Fourier transform for training. Cited in [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication#real-kernels).
- **Lavin, A., and Gray, S. (2016). "Fast Algorithms for Convolutional Neural Networks."** 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 4013–4021. [DOI](https://doi.org/10.1109/CVPR.2016.435). Winograd's minimal filtering algorithms for small convolutions. Cited in [Convolution as Matrix Multiplication](/course/part-9/theory/04-convolution-as-matrix-multiplication#real-kernels).

## Part X sources

- D. Bahdanau, K. Cho, Y. Bengio (2014). *Neural Machine Translation by Jointly Learning to Align and Translate.* arXiv:1409.0473. https://arxiv.org/abs/1409.0473
- A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin (2017). *Attention Is All You Need.* arXiv:1706.03762. https://arxiv.org/abs/1706.03762
- K. He, X. Zhang, S. Ren, J. Sun (2015). *Deep Residual Learning for Image Recognition.* arXiv:1512.03385. https://arxiv.org/abs/1512.03385
- J. L. Ba, J. R. Kiros, G. E. Hinton (2016). *Layer Normalization.* arXiv:1607.06450. https://arxiv.org/abs/1607.06450
- R. Xiong, Y. Yang, D. He, K. Zheng, S. Zheng, C. Xing, H. Zhang, Y. Lan, L. Wang, T.-Y. Liu (2020). *On Layer Normalization in the Transformer Architecture.* ICML 2020 (journal_ref on arXiv). arXiv:2002.04745. https://arxiv.org/abs/2002.04745
- A. Haviv, O. Ram, O. Press, P. Izsak, O. Levy (2022). *Transformer Language Models without Positional Encodings Still Learn Positional Information.* arXiv:2203.16634. https://arxiv.org/abs/2203.16634

### Data and its status (pages fetched 2026-12-26)

- U.S. National Archives, *Declaration of Independence: A Transcription.* https://www.archives.gov/founding-docs/declaration-transcript (states that it is a transcription of the Stone Engraving of the parchment Declaration and that "the spelling and punctuation reflect the original").
- P. B. Hirtle, *Copyright Term and the Public Domain in the United States*, Cornell University Library (chart "Last updated 1 January, 2026"). https://guides.library.cornell.edu/copyright/publicdomain — row: published in the U.S. "Before 1931": "None. In the public domain due to copyright expiration".

## Part XI sources

- T. Preston-Werner. *Semantic Versioning 2.0.0.* https://semver.org/spec/v2.0.0.html — summary rules for MAJOR, MINOR and PATCH; rule 4: "Major version zero (0.y.z) is for initial development. Anything MAY change at any time."
- The Cargo Book, *SemVer Compatibility.* https://doc.rust-lang.org/cargo/reference/semver.html — "only changes in the left-most non-zero component are considered incompatible"; adding enum variants without `non_exhaustive` is a major change.
- The Cargo Book, *Environment Variables.* https://doc.rust-lang.org/cargo/reference/environment-variables.html — `CARGO_BIN_EXE_<name>`: "The absolute path to a binary target's executable", set for integration tests and benchmarks.
- Y. Shafranovich (October 2005). *Common Format and MIME Type for Comma-Separated Values (CSV) Files.* RFC 4180. https://www.rfc-editor.org/rfc/rfc4180
- The Open Group Base Specifications Issue 8, IEEE Std 1003.1-2024, §12.2 *Utility Syntax Guidelines*, Guideline 10. https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap12.html
- W3C (24 June 2025). *Portable Network Graphics (PNG) Specification (Third Edition).* W3C Recommendation. https://www.w3.org/TR/png-3/ — §5.2 signature; §5.4 critical and ancillary chunks.
- Rust standard library documentation: `std::env::args` (panics on non-Unicode arguments), `std::process::ExitCode`, `std::io::stdout` (line-buffered when connected to a terminal), `std::io::stderr` ("This handle is not buffered"), `std::fmt` (no locale). https://doc.rust-lang.org/std/
- clap 4.6.10 documentation, `clap::error::Error::exit` and `exit_code` (status 2 for errors printed to stderr, 0 otherwise). https://docs.rs/clap/latest/clap/error/struct.Error.html

## Part XII sources

- N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting.* Journal of Machine Learning Research 15(56):1929–1958. https://jmlr.org/papers/v15/srivastava14a.html. Abstract: "This prevents units from co-adapting too much", and at test time "a single unthinned network that has smaller weights".
- S. Ioffe and C. Szegedy (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* arXiv:1502.03167. https://arxiv.org/abs/1502.03167
- S. Santurkar, D. Tsipras, A. Ilyas and A. Madry (2018). *How Does Batch Normalization Help Optimization?* arXiv:1805.11604. https://arxiv.org/abs/1805.11604. Abstract: "such distributional stability of layer inputs has little to do with the success of BatchNorm", and "it makes the optimization landscape significantly smoother".
- R. Pascanu, T. Mikolov and Y. Bengio (2012). *On the difficulty of training Recurrent Neural Networks.* arXiv:1211.5063. https://arxiv.org/abs/1211.5063. Abstract: "We propose a gradient norm clipping strategy to deal with exploding gradients".
- P. Goyal et al. (2017). *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour.* arXiv:1706.02677. https://arxiv.org/abs/1706.02677. Abstract: "a new warmup scheme that overcomes optimization challenges early in training".
- I. Loshchilov and F. Hutter (2016). *SGDR: Stochastic Gradient Descent with Warm Restarts.* arXiv:1608.03983. https://arxiv.org/abs/1608.03983
