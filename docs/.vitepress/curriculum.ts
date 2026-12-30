/**
 * Deriva's information architecture: the single source for the sidebar, the
 * Complete Roadmap page and the Learning Progress page.
 *
 * An item with a `link` is **available** (its page exists). An item without
 * one is **upcoming**: listed so the learner can see the destination, but not
 * written yet. "Completed" is not stored here. It is recorded by the learner
 * in their own browser with the checkbox at the end of each trackable page
 * (see theme/progress.ts).
 *
 * To publish an item: write its page, then add its `link` here.
 */

/** What kind of work an item is. Progress is reported separately per kind. */
export type Kind =
  | 'theory'
  | 'implementation'
  | 'exercises'
  | 'experiments'
  | 'checkpoint'
  | 'research'
  | 'page'

export interface Item {
  readonly title: string
  /** Present only when the page exists. */
  readonly link?: string
}

export interface Group {
  readonly title: string
  readonly kind: Kind
  /** Number the items in the sidebar (1., 2., …). */
  readonly numbered: boolean
  readonly items: readonly (Item & { readonly kind?: Kind })[]
}

export interface Part {
  readonly id: string
  readonly title: string
  /** The release that will deliver this part. */
  readonly release: string
  readonly goal: string
  readonly groups: readonly Group[]
  readonly checkpoint?: Item
}

export interface Section {
  readonly title: string
  readonly items: readonly Item[]
}

/** The part the current release is about. It is expanded in the sidebar. */
export const CURRENT_PART = 'VIII'

const theory = (...items: Item[]): Group => ({ title: 'Theory', kind: 'theory', numbered: true, items })
const implementation = (...items: Item[]): Group => ({
  title: 'Implementation',
  kind: 'implementation',
  numbered: true,
  items,
})
const practice = (...items: (Item & { kind: Kind })[]): Group => ({
  title: 'Practice & Experiments',
  kind: 'exercises',
  numbered: false,
  items,
})
const exercises = (title: string, link?: string) => ({ title, link, kind: 'exercises' as const })
const experiments = (title: string, link?: string) => ({ title, link, kind: 'experiments' as const })

export const learningJourney: Section = {
  title: 'Learning Journey',
  items: [
    { title: 'Start Here', link: '/course/' },
    { title: 'How to Use This Course', link: '/course/how-to-use' },
    { title: 'Complete Roadmap', link: '/course/roadmap' },
    { title: 'Learning Progress', link: '/course/progress' },
  ],
}

export const parts: readonly Part[] = [
  {
    id: 'I',
    title: 'Mathematical & Programming Foundations',
    release: '0.1–0.3',
    goal: 'The mathematics and Rust needed for automatic differentiation.',
    groups: [
      { ...theory(
        { title: 'Understanding Functions', link: '/course/theory/01-functions' },
        { title: 'Understanding Derivatives', link: '/course/theory/02-derivatives' },
        { title: 'Numbers Inside a Computer', link: '/course/theory/06-numbers-inside-a-computer' },
        { title: 'Floating-Point Precision', link: '/course/theory/07-floating-point-precision' },
        { title: 'Rust Building Blocks', link: '/course/theory/08-rust-building-blocks' },
      ), title: 'Theory · Single-variable foundations', numbered: false },
      { ...implementation(
        { title: 'Numerical Derivatives in Rust', link: '/course/implementation/01-numerical-derivatives' },
      ), title: 'Implementation · Derivatives', numbered: false },
      { ...theory(
        { title: 'The Chain Rule', link: '/course/theory/03-the-chain-rule' },
        { title: 'Partial Derivatives', link: '/course/theory/04-partial-derivatives' },
        { title: 'Gradients', link: '/course/theory/05-gradients' },
      ), title: 'Theory · Chain rule and gradients', numbered: false },
      { ...implementation(
        { title: 'Numerical Gradients', link: '/course/implementation/02-numerical-gradients' },
        { title: 'Gradient Descent', link: '/course/implementation/03-gradient-descent' },
      ), title: 'Implementation · Gradients', numbered: false },
      practice(
        exercises('Foundations Exercises', '/course/practice/foundations-exercises'),
        experiments('Numerical Accuracy Experiments', '/course/practice/numerical-accuracy-experiments'),
      ),
    ],
    checkpoint: { title: 'Part I Checkpoint', link: '/course/practice/part-1-checkpoint' },
  },
  {
    id: 'II',
    title: 'Automatic Differentiation',
    release: '0.4–0.5',
    goal: 'Compute exact derivatives of any program automatically.',
    groups: [
      theory(
          { title: 'What Is Automatic Differentiation?', link: '/course/part-2/theory/01-what-is-automatic-differentiation' },
          { title: 'Numerical vs Symbolic vs Automatic Differentiation', link: '/course/part-2/theory/02-numerical-vs-symbolic-vs-automatic-differentiation' },
          { title: 'Computational Graphs', link: '/course/part-2/theory/03-computational-graphs' },
          { title: 'Forward-Mode Differentiation', link: '/course/part-2/theory/04-forward-mode-differentiation' },
          { title: 'Reverse-Mode Differentiation', link: '/course/part-2/theory/05-reverse-mode-differentiation' },
          { title: 'The Chain Rule in Computational Graphs', link: '/course/part-2/theory/06-the-chain-rule-in-computational-graphs' },
          { title: 'Backpropagation', link: '/course/part-2/theory/07-backpropagation' },
          { title: 'Topological Sorting', link: '/course/part-2/theory/08-topological-sorting' },
          { title: 'Gradient Accumulation', link: '/course/part-2/theory/09-gradient-accumulation' },
      ),
      implementation(
          { title: 'Building a Scalar Value', link: '/course/part-2/implementation/01-building-a-scalar-value' },
          { title: 'Representing Operations as Nodes', link: '/course/part-2/implementation/02-representing-operations-as-nodes' },
          { title: 'Building a Computational Graph', link: '/course/part-2/implementation/03-building-a-computational-graph' },
          { title: 'Implementing Topological Traversal', link: '/course/part-2/implementation/04-implementing-topological-traversal' },
          { title: 'Implementing Backward Propagation', link: '/course/part-2/implementation/05-implementing-backward-propagation' },
          { title: 'Building the Scalar Autograd Engine', link: '/course/part-2/implementation/06-building-the-scalar-autograd-engine' },
          { title: 'Micrograd-Style Experiments', link: '/course/part-2/implementation/07-micrograd-style-experiments' },
      ),
      practice(exercises('Autograd Exercises', '/course/part-2/practice/exercises'), experiments('Gradient Checking Experiments', '/course/part-2/practice/experiments')),
    ],
    checkpoint: { title: 'Part II Checkpoint', link: '/course/part-2/practice/checkpoint' },
  },
  {
    id: 'III',
    title: 'Tensor Computing',
    release: '0.6',
    goal: 'The numerical representations behind modern deep learning.',
    groups: [
      theory(
          { title: 'Scalars, Vectors, Matrices and Tensors', link: '/course/part-3/theory/01-scalars-vectors-matrices-and-tensors' },
          { title: 'Tensor Shapes and Dimensions', link: '/course/part-3/theory/02-tensor-shapes-and-dimensions' },
          { title: 'Memory Layout and Strides', link: '/course/part-3/theory/03-memory-layout-and-strides' },
          { title: 'Contiguous vs Non-contiguous Memory', link: '/course/part-3/theory/04-contiguous-vs-non-contiguous-memory' },
          { title: 'Broadcasting', link: '/course/part-3/theory/05-broadcasting' },
          { title: 'Element-wise Operations', link: '/course/part-3/theory/06-element-wise-operations' },
          { title: 'Reductions', link: '/course/part-3/theory/07-reductions' },
          { title: 'Matrix Multiplication', link: '/course/part-3/theory/08-matrix-multiplication' },
          { title: 'Numerical Precision in Tensor Computing', link: '/course/part-3/theory/09-numerical-precision-in-tensor-computing' },
          { title: 'Tensor Differentiation', link: '/course/part-3/theory/10-tensor-differentiation' },
      ),
      implementation(
          { title: 'Building a Tensor Type', link: '/course/part-3/implementation/01-building-a-tensor-type' },
          { title: 'Tensor Indexing', link: '/course/part-3/implementation/02-tensor-indexing' },
          { title: 'Tensor Operations', link: '/course/part-3/implementation/03-tensor-operations' },
          { title: 'Broadcasting Engine', link: '/course/part-3/implementation/04-broadcasting-engine' },
          { title: 'Matrix Multiplication', link: '/course/part-3/implementation/05-matrix-multiplication' },
          { title: 'Tensor Autograd', link: '/course/part-3/implementation/06-tensor-autograd' },
      ),
      practice(exercises('Tensor Exercises', '/course/part-3/practice/exercises'), experiments('Memory Layout Experiments', '/course/part-3/practice/experiments')),
    ],
    checkpoint: { title: 'Part III Checkpoint', link: '/course/part-3/practice/checkpoint' },
  },
  {
    id: 'IV',
    title: 'Neural Networks',
    release: '0.7',
    goal: 'Build and train neural networks.',
    groups: [
      theory(
          { title: 'What Is a Neuron?', link: '/course/part-4/theory/01-what-is-a-neuron' },
          { title: 'Weights and Biases', link: '/course/part-4/theory/02-weights-and-biases' },
          { title: 'Activation Functions', link: '/course/part-4/theory/03-activation-functions' },
          { title: 'Layers and Networks', link: '/course/part-4/theory/04-layers-and-networks' },
          { title: 'Loss Functions', link: '/course/part-4/theory/05-loss-functions' },
          { title: 'Optimizers', link: '/course/part-4/theory/06-optimizers' },
          { title: 'Training and Evaluation', link: '/course/part-4/theory/07-training-and-evaluation' },
          { title: 'Overfitting and Regularization', link: '/course/part-4/theory/08-overfitting-and-regularization' },
          { title: 'Weight Initialization', link: '/course/part-4/theory/09-weight-initialization' },
      ),
      implementation(
          { title: 'Linear Layer', link: '/course/part-4/implementation/01-linear-layer' },
          { title: 'Activation Functions', link: '/course/part-4/implementation/02-activation-functions' },
          { title: 'Multilayer Perceptron', link: '/course/part-4/implementation/03-multilayer-perceptron' },
          { title: 'Loss Functions', link: '/course/part-4/implementation/04-loss-functions' },
          { title: 'Optimizers', link: '/course/part-4/implementation/05-optimizers' },
          { title: 'Training Loop', link: '/course/part-4/implementation/06-training-loop' },
          { title: 'XOR Experiment', link: '/course/part-4/implementation/07-xor-experiment' },
          { title: 'First Classification Model', link: '/course/part-4/implementation/08-first-classification-model' },
      ),
      practice(exercises('Neural Network Exercises', '/course/part-4/practice/exercises'), experiments('Training Experiments', '/course/part-4/practice/experiments')),
    ],
    checkpoint: { title: 'Part IV Checkpoint', link: '/course/part-4/practice/checkpoint' },
  },
  {
    id: 'V',
    title: 'CPU Architecture & Parallel Computing',
    release: '0.8',
    goal: 'How numerical work runs efficiently on CPUs.',
    groups: [
      theory(
          { title: 'How a CPU Works', link: '/course/part-5/theory/01-how-a-cpu-works' },
          { title: 'Cores and Threads', link: '/course/part-5/theory/02-cores-and-threads' },
          { title: 'Cache Hierarchy', link: '/course/part-5/theory/03-cache-hierarchy' },
          { title: 'Memory Bandwidth', link: '/course/part-5/theory/04-memory-bandwidth' },
          { title: 'SIMD', link: '/course/part-5/theory/05-simd' },
          { title: 'Parallelism vs Concurrency', link: '/course/part-5/theory/06-parallelism-vs-concurrency' },
          { title: 'Data Parallelism', link: '/course/part-5/theory/07-data-parallelism' },
          { title: 'Work Partitioning', link: '/course/part-5/theory/08-work-partitioning' },
          { title: 'Synchronization', link: '/course/part-5/theory/09-synchronization' },
          { title: 'Rayon', link: '/course/part-5/theory/10-rayon' },
          { title: 'BLAS', link: '/course/part-5/theory/11-blas' },
      ),
      implementation(
          { title: 'Sequential Tensor Operations', link: '/course/part-5/implementation/01-sequential-tensor-operations' },
          { title: 'Parallel Tensor Operations', link: '/course/part-5/implementation/02-parallel-tensor-operations' },
          { title: 'Parallel Reductions', link: '/course/part-5/implementation/03-parallel-reductions' },
          { title: 'Optimized Matrix Multiplication', link: '/course/part-5/implementation/04-optimized-matrix-multiplication' },
          { title: 'Benchmarking CPU Execution', link: '/course/part-5/implementation/05-benchmarking-cpu-execution' },
      ),
      practice(exercises('Parallelism Exercises', '/course/part-5/practice/exercises'), experiments('Sequential vs Parallel Experiments', '/course/part-5/practice/experiments')),
    ],
    checkpoint: { title: 'Part V Checkpoint', link: '/course/part-5/practice/checkpoint' },
  },
  {
    id: 'VI',
    title: 'GPU Computing',
    release: '0.9',
    goal: 'GPU execution and a GPU backend.',
    groups: [
      theory(
          { title: 'CPU vs GPU Architecture', link: '/course/part-6/theory/01-cpu-vs-gpu-architecture' },
          { title: 'GPU Execution Model', link: '/course/part-6/theory/02-gpu-execution-model' },
          { title: 'Threads and Thread Blocks', link: '/course/part-6/theory/03-threads-and-thread-blocks' },
          { title: 'GPU Memory Hierarchy', link: '/course/part-6/theory/04-gpu-memory-hierarchy' },
          { title: 'Host and Device Memory', link: '/course/part-6/theory/05-host-and-device-memory' },
          { title: 'GPU Kernels', link: '/course/part-6/theory/06-gpu-kernels' },
          { title: 'Parallel Reductions', link: '/course/part-6/theory/07-parallel-reductions' },
          { title: 'GPU Matrix Multiplication', link: '/course/part-6/theory/08-gpu-matrix-multiplication' },
          { title: 'GPU Synchronization', link: '/course/part-6/theory/09-gpu-synchronization' },
          { title: 'GPU Profiling', link: '/course/part-6/theory/10-gpu-profiling' },
      ),
      implementation(
          { title: 'GPU Device Initialization', link: '/course/part-6/implementation/01-gpu-device-initialization' },
          { title: 'Memory Transfers', link: '/course/part-6/implementation/02-memory-transfers' },
          { title: 'Element-wise GPU Operations', link: '/course/part-6/implementation/03-element-wise-gpu-operations' },
          { title: 'Reduction Kernels', link: '/course/part-6/implementation/04-reduction-kernels' },
          { title: 'Matrix Multiplication Kernel', link: '/course/part-6/implementation/05-matrix-multiplication-kernel' },
          { title: 'CPU/GPU Backend Comparison', link: '/course/part-6/implementation/06-cpu-gpu-backend-comparison' },
      ),
      practice(exercises('GPU Exercises', '/course/part-6/practice/exercises'), experiments('Transfer Overhead Experiments', '/course/part-6/practice/experiments')),
    ],
    checkpoint: { title: 'Part VI Checkpoint', link: '/course/part-6/practice/checkpoint' },
  },
  {
    id: 'VII',
    title: 'Deep Learning Systems',
    release: '1.0',
    goal: 'Bring the engine together into a coherent system.',
    groups: [
      theory(
          { title: 'Execution Engines', link: '/course/part-7/theory/01-execution-engines' },
          { title: 'Dynamic vs Static Computational Graphs', link: '/course/part-7/theory/02-dynamic-vs-static-computational-graphs' },
          { title: 'Graph Optimization', link: '/course/part-7/theory/03-graph-optimization' },
          { title: 'Operator Fusion', link: '/course/part-7/theory/04-operator-fusion' },
          { title: 'Memory Planning', link: '/course/part-7/theory/05-memory-planning' },
          { title: 'Kernel Selection', link: '/course/part-7/theory/06-kernel-selection' },
          { title: 'Mixed Precision', link: '/course/part-7/theory/07-mixed-precision' },
          { title: 'Serialization', link: '/course/part-7/theory/08-serialization' },
      ),
      implementation(
          { title: 'Execution Backend Abstraction', link: '/course/part-7/implementation/01-execution-backend-abstraction' },
          { title: 'Graph Execution', link: '/course/part-7/implementation/02-graph-execution' },
          { title: 'Operator Fusion Experiments', link: '/course/part-7/implementation/03-operator-fusion-experiments' },
          { title: 'Memory Optimization', link: '/course/part-7/implementation/04-memory-optimization' },
          { title: 'Model Serialization', link: '/course/part-7/implementation/05-model-serialization' },
          { title: 'Integrated Training Engine', link: '/course/part-7/implementation/06-integrated-training-engine' },
      ),
      practice(exercises('Systems Exercises', '/course/part-7/practice/exercises'), experiments('Systems Experiments', '/course/part-7/practice/experiments')),
    ],
    checkpoint: { title: 'Part VII Checkpoint', link: '/course/part-7/practice/checkpoint' },
  },
  {
    id: 'VIII',
    title: 'Research & Advanced Topics',
    release: 'Research-driven',
    goal: 'Investigate and extend the engine. Topics are chosen by what earlier parts teach.',
    groups: [
      {
        title: 'Research Foundations',
        kind: 'research',
        numbered: false,
        items: [{ title: 'Reading Research Papers', link: '/course/part-8/research-foundations/reading-research-papers' }, { title: 'Designing Experiments', link: '/course/part-8/research-foundations/designing-experiments' }, { title: 'Reproducible Measurements', link: '/course/part-8/research-foundations/reproducible-measurements' }, { title: 'Evaluating on Held-Out Data', link: '/course/part-8/research-foundations/held-out-evaluation' }],
      },
      {
        title: 'Advanced Theory',
        kind: 'research',
        numbered: false,
        items: [
          { title: 'Higher-Order Differentiation', link: '/course/part-8/advanced-theory/higher-order-differentiation' },
          { title: 'Sparse Tensors', link: '/course/part-8/advanced-theory/sparse-tensors' },
          { title: 'Quantization', link: '/course/part-8/advanced-theory/quantization' },
          { title: 'Graph Compilation', link: '/course/part-8/advanced-theory/graph-compilation' },
          { title: 'Distributed Training', link: '/course/part-8/advanced-theory/distributed-training' },
        ],
      },
      {
        title: 'Implementation Experiments',
        kind: 'research',
        numbered: false,
        items: [{ title: 'Custom GPU Kernels', link: '/course/part-8/implementation-experiments/custom-gpu-kernels' }, { title: 'Automatic Kernel Selection', link: '/course/part-8/implementation-experiments/automatic-kernel-selection' }, { title: 'Hessian-Vector Products', link: '/course/part-8/implementation-experiments/hessian-vector-products' }, { title: 'Sparse Matrix Products', link: '/course/part-8/implementation-experiments/sparse-matrix-products' }, { title: 'Capstone: Iris Classifier', link: '/course/part-8/implementation-experiments/iris-capstone' }, { title: 'Int8 Quantization of the Iris Model', link: '/course/part-8/implementation-experiments/iris-int8-quantization' }, { title: 'Simulated Reduced-Precision Training', link: '/course/part-8/implementation-experiments/reduced-precision-training' }],
      },
      {
        title: 'Research Projects',
        kind: 'research',
        numbered: false,
        items: [{ title: 'Independent Research Projects', link: '/course/part-8/research-projects/independent-research-projects' }],
      },
    ],
  },
  {
    id: 'IX',
    title: 'Convolutional Networks',
    release: 'After 1.0',
    goal: 'Learn how convolution exploits the structure of images, and build it from the engine you have.',
    groups: [
      theory(
        { title: 'Images as Tensors', link: '/course/part-9/theory/01-images-as-tensors' },
        { title: 'Convolution and Cross-Correlation', link: '/course/part-9/theory/02-convolution' },
        { title: 'Channels, Filters and Parameter Sharing', link: '/course/part-9/theory/03-channels-filters-and-sharing' },
        { title: 'Convolution as Matrix Multiplication', link: '/course/part-9/theory/04-convolution-as-matrix-multiplication' },
        { title: 'Backpropagation Through Convolution', link: '/course/part-9/theory/05-backpropagation-through-convolution' },
        { title: 'Pooling and CNN Architecture', link: '/course/part-9/theory/06-pooling-and-cnn-architecture' },
      ),
      implementation(
        { title: 'Patches as a Matrix', link: '/course/part-9/implementation/01-patches-as-a-matrix' },
        { title: 'Convolution Layer', link: '/course/part-9/implementation/02-convolution-layer' },
        { title: 'Pooling', link: '/course/part-9/implementation/03-pooling' },
        { title: 'Synthetic Shape Images', link: '/course/part-9/implementation/04-synthetic-shape-images' },
        { title: 'Capstone: MLP versus CNN', link: '/course/part-9/implementation/05-mlp-versus-cnn' },
      ),
      practice(exercises('Convolution Exercises', '/course/part-9/practice/exercises'), experiments('Convolution Experiments', '/course/part-9/practice/experiments')),
    ],
    checkpoint: { title: 'Part IX Checkpoint', link: '/course/part-9/practice/checkpoint' },
  },
  {
    id: 'X',
    title: 'Attention and Transformers',
    release: 'After 1.0',
    goal: 'Understand attention and build a small transformer that learns from text.',
    groups: [
      theory(
        { title: 'Sequences and Tokens', link: '/course/part-10/theory/01-sequences-and-tokens' },
        { title: 'Embeddings', link: '/course/part-10/theory/02-embeddings' },
        { title: 'Attention', link: '/course/part-10/theory/03-attention' },
        { title: 'Softmax Stability and Masking', link: '/course/part-10/theory/04-softmax-stability-and-masking' },
        { title: 'Positional Information', link: '/course/part-10/theory/05-positional-information' },
        { title: 'The Transformer Block', link: '/course/part-10/theory/06-the-transformer-block' },
        { title: 'Training Language Models', link: '/course/part-10/theory/07-training-language-models' },
      ),
      implementation(
        { title: 'Tokens, Embeddings and Positions', link: '/course/part-10/implementation/01-tokens-and-embeddings' },
        { title: 'Scaled Dot-Product Attention', link: '/course/part-10/implementation/02-scaled-dot-product-attention' },
        { title: 'The Transformer Block', link: '/course/part-10/implementation/03-transformer-block' },
        { title: 'The Transformer and the k-back Task', link: '/course/part-10/implementation/04-transformer-and-k-back-task' },
        { title: 'A Character Language Model', link: '/course/part-10/implementation/05-character-language-model' },
      ),
      practice(exercises('Attention and Transformer Exercises', '/course/part-10/practice/exercises'), experiments('Attention and Transformer Experiments', '/course/part-10/practice/experiments')),
    ],
    checkpoint: { title: 'Part X Checkpoint', link: '/course/part-10/practice/checkpoint' },
  },
  {
    id: 'XI',
    title: 'Shipping Deriva',
    release: 'After 1.0',
    goal: 'Turn the engine into a product: one crate to depend on, files that store data and models, and a command-line program for every model type.',
    groups: [
      theory(
        { title: 'Crates, Workspaces and API Surfaces', link: '/course/part-11/theory/01-crates-workspaces-and-api-surfaces' },
        { title: 'Command-Line Programs', link: '/course/part-11/theory/02-command-line-programs' },
        { title: 'File Formats and Versioning', link: '/course/part-11/theory/03-file-formats-and-versioning' },
        { title: 'Loading and Validating Data', link: '/course/part-11/theory/04-loading-and-validating-data' },
      ),
      implementation(
        { title: 'Loading Data', link: '/course/part-11/implementation/01-loading-data' },
        { title: 'Saving and Loading Models', link: '/course/part-11/implementation/02-saving-and-loading-models' },
        { title: 'The Umbrella Crate', link: '/course/part-11/implementation/03-the-umbrella-crate' },
        { title: 'The Command-Line Program', link: '/course/part-11/implementation/04-the-command-line-program' },
        { title: 'Shipping All Three Models', link: '/course/part-11/implementation/05-shipping-all-three-models' },
      ),
      practice(exercises('Part XI Exercises', '/course/part-11/practice/exercises'), experiments('Part XI Experiments', '/course/part-11/practice/experiments')),
    ],
    checkpoint: { title: 'Part XI Checkpoint', link: '/course/part-11/practice/checkpoint' },
  },
  {
    id: 'XII',
    title: 'Training Better Networks',
    release: 'After 1.0',
    goal: 'Train deeper and more reliably: learning-rate schedules, gradient clipping, dropout with explicit training and evaluation modes, batch normalization, and three new differentiable operations, sqrt, max and gather.',
    groups: [
      theory(
        { title: 'Square Roots, Maxima and Gathers', link: '/course/part-12/theory/01-square-roots-maxima-and-gathers' },
        { title: 'Learning-Rate Schedules', link: '/course/part-12/theory/02-learning-rate-schedules' },
        { title: 'Exploding Gradients and Clipping', link: '/course/part-12/theory/03-exploding-gradients-and-clipping' },
        { title: 'Dropout and Training Modes', link: '/course/part-12/theory/04-dropout-and-training-modes' },
        { title: 'Batch Normalization', link: '/course/part-12/theory/05-batch-normalization' },
      ),
      implementation(
        { title: 'New Autograd Operations', link: '/course/part-12/implementation/01-new-autograd-operations' },
        { title: 'Losses from the New Operations', link: '/course/part-12/implementation/02-losses-from-the-new-operations' },
        { title: 'Schedules and Clipping', link: '/course/part-12/implementation/03-schedules-and-clipping' },
        { title: 'Training Modes and Dropout', link: '/course/part-12/implementation/04-training-modes-and-dropout' },
        { title: 'Batch Normalization in Code', link: '/course/part-12/implementation/05-batch-normalization' },
        { title: 'Measuring the Techniques', link: '/course/part-12/implementation/06-measuring-the-techniques' },
      ),
      practice(exercises('Part XII Exercises', '/course/part-12/practice/exercises'), experiments('Part XII Experiments', '/course/part-12/practice/experiments')),
    ],
    checkpoint: { title: 'Part XII Checkpoint', link: '/course/part-12/practice/checkpoint' },
  },
]

export const visualLab: Section = {
  title: 'Visual Laboratory',
  items: [
    { title: 'Overview', link: '/visual-lab/' },
    { title: 'Function Explorer', link: '/visual-lab/function-explorer' },
    { title: 'Derivative Explorer', link: '/visual-lab/derivative-explorer' },
    { title: 'Gradient Explorer', link: '/visual-lab/gradient-explorer' },
    { title: 'Computational Graph Inspector', link: '/visual-lab/computational-graph-inspector' },
    { title: 'Backpropagation Animator', link: '/visual-lab/backpropagation-animator' },
    { title: 'Tensor Explorer', link: '/visual-lab/tensor-explorer' },
    { title: 'Neural Network Playground', link: '/visual-lab/neural-network-playground' },
    { title: 'CPU/GPU Execution Inspector', link: '/visual-lab/cpu-gpu-execution-inspector' },
    { title: 'Convolution Explorer', link: '/visual-lab/convolution-explorer' },
    { title: 'Attention Explorer', link: '/visual-lab/attention-explorer' },
  ],
}

export const engineeringWorkshop: Section = {
  title: 'Engineering Workshop',
  items: [
    { title: 'Project Architecture', link: '/architecture/' },
    { title: 'Crate Structure', link: '/workshop/crate-structure' },
    { title: 'Development Setup', link: '/workshop/development-setup' },
    { title: 'Testing Strategy', link: '/workshop/testing-strategy' },
    { title: 'Benchmarking', link: '/workshop/benchmarking' },
    { title: 'Build & Release', link: '/workshop/build-and-release' },
  ],
}

export const referenceLibrary: Section = {
  title: 'Reference Library',
  items: [
    { title: 'Glossary', link: '/glossary/' },
    { title: 'Mathematical Notation', link: '/reference/notation' },
    { title: 'Rust Concepts', link: '/reference/rust-concepts' },
    { title: 'Algorithms & Data Structures', link: '/reference/algorithms' },
    { title: 'Technology Decisions', link: '/reference/technology-decisions' },
    { title: 'Bibliography', link: '/reference/bibliography' },
  ],
}

export const researchJournal: Section = {
  title: 'Research Journal',
  items: [
    { title: 'Research Questions', link: '/research-notes/questions' },
    { title: 'Experiments', link: '/research-notes/' },
    { title: 'Observations & Findings', link: '/research-notes/findings' },
    { title: 'Architecture Decisions', link: '/architecture/decisions' },
    { title: 'Future Investigations', link: '/research-notes/future' },
  ],
}

/** Pages that carry a "Mark complete" checkbox, with their kind and part. */
export interface Trackable {
  readonly link: string
  readonly title: string
  readonly kind: Kind
  readonly part: string
}

export function trackables(): Trackable[] {
  return parts.flatMap((part) => [
    ...part.groups.flatMap((group) =>
      group.items.flatMap((item) =>
        item.link ? [{ link: item.link, title: item.title, kind: item.kind ?? group.kind, part: part.id }] : [],
      ),
    ),
    ...(part.checkpoint?.link
      ? [{ link: part.checkpoint.link, title: part.checkpoint.title, kind: 'checkpoint' as const, part: part.id }]
      : []),
  ])
}

/** Every item of a part, available or not, with its kind. */
export function partItems(part: Part): (Item & { kind: Kind })[] {
  return [
    ...part.groups.flatMap((g) => g.items.map((item) => ({ ...item, kind: item.kind ?? g.kind }))),
    ...(part.checkpoint ? [{ ...part.checkpoint, kind: 'checkpoint' as const }] : []),
  ]
}
