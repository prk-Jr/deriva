# Tensor Explorer

A **tensor** is a block of numbers with a **shape**, such as $(3, 4)$ for 3 rows and 4 columns. Computer memory is a single line of cells, so a tensor also needs a rule that turns an index into a position on that line.

That rule uses one **stride** per dimension (how far to move in memory when that index grows by one) and an **offset** (where the first element is):

$$
\text{position} = \text{offset} + i_0 s_0 + i_1 s_1 + \dots
$$

Here $i_d$ is the index and $s_d$ the stride in dimension $d$. Part III, Tensor Computing, teaches each of these ideas in full.

<TensorExplorer />

## Guided experiments

1. **Index to position.** With shape $(3, 4)$, predict the position of element $[2, 1]$, then select it. You should find $0 + 2\times4 + 1\times1 = 9$. *(Compare with [what a function is](/course/theory/01-functions#_1-the-idea-a-rule-that-turns-each-input-into-exactly-one-output): one index in, one position out.)*
2. **Transpose moves nothing.** Press Transpose. The strides change from $(4, 1)$ to $(1, 4)$, the memory cells stay where they are, and the read order becomes `0 4 8 1 …`. The view is no longer contiguous. The slice controls always refer to the dimensions of the base tensor: the slice is applied first and the transpose afterwards, so while Transpose is pressed, the last two base dimensions appear swapped in the view.
3. **Rows against columns.** Reset. Slice dimension 0 from 1 to 3: the result is contiguous. Now slice dimension 1 from 1 to 3: it is not. Explain the difference from the read order.
4. **Skipping.** Slice dimension 1 from 0 to 4 with step 2. Which stride changed, and by what factor?
5. **Broadcasting.** With $(3, 1)$ and $(1, 4)$, select a result element and see which element of each operand it reads. Each stretched dimension has stride $0$.
6. **An incompatible pair.** Enter `2,3` and `2`. Shapes are aligned **on the right**, so $3$ meets $2$ and neither is $1$: an error. Now try `2,1`. Why does it work?

## Limits

Broadcast shapes may have at most three dimensions, each of size at most 6. An empty shape is a **scalar**, a single number. Strides here count elements. Some libraries count bytes, which multiplies each stride by the element size (8 for `f64`; see [Numbers Inside a Computer](/course/theory/06-numbers-inside-a-computer)).
