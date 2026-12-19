# Tutorial notebooks

These notebooks accompany the tutorials on [geometric algebra](../../tutorial/geometric-algebra/00-introduction.md) and [extensors](../../tutorial/extensors/00-introduction.md). Each chapter’s notebook sets up its own algebra and runs independently. The applications at the end show where the same idea leads in a larger calculation.

Both `print(a)` and `a.pretty()` show the batch shape and oriented type on the first line. For example, `[] Vector+` describes a single vector and `[20, 30] Vector+` describes a grid of vectors.

`print(a)` shows the stored coefficients. In a notebook, `a.pretty()` labels the columns of a vector with its basis blades. For a linear map, each column gives the image of one input blade and each row names an output blade. A bilinear map has one table per output blade, named in the upper left corner. The first input selects the row and the second selects the column.

For large batches and fields, `a.pretty()` shows up to eight multivectors or four maps. The indices identify the entries shown and dots mark gaps. For example, `a[3, 5].pretty()` shows the entry at index `[3, 5]` in the grid. `print(a.coefficient_table())` shows the entire table.

## Geometric algebra

A unit vector squares to one in any direction in Euclidean space. Applying this rule to a diagonal between two axes determines how their product changes when the order is reversed.

| Chapter | Source | Run |
| --- | --- | --- |
| [1. The scalar product of vectors](../../tutorial/geometric-algebra/01-the-scalar-product.md) | [Notebook](geometric-algebra/01-the-scalar-product.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/01-the-scalar-product.ipynb) |
| [2. The geometric product of vectors](../../tutorial/geometric-algebra/02-the-geometric-product.md) | [Notebook](geometric-algebra/02-the-geometric-product.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/02-the-geometric-product.ipynb) |
| [3. The scalar product within the geometric product](../../tutorial/geometric-algebra/03-the-scalar-product-within-the-geometric-product.md) | [Notebook](geometric-algebra/03-the-scalar-product-within-the-geometric-product.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/03-the-scalar-product-within-the-geometric-product.ipynb) |
| [4. Products of bivectors](../../tutorial/geometric-algebra/04-products-of-bivectors.md) | [Notebook](geometric-algebra/04-products-of-bivectors.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/04-products-of-bivectors.ipynb) |
| [5. The algebra of scalars and bivectors](../../tutorial/geometric-algebra/05-the-algebra-of-scalars-and-bivectors.md) | [Notebook](geometric-algebra/05-the-algebra-of-scalars-and-bivectors.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/05-the-algebra-of-scalars-and-bivectors.ipynb) |
| [6. The basis elements of three-dimensional space](../../tutorial/geometric-algebra/06-the-basis-elements-of-three-dimensional-space.md) | [Notebook](geometric-algebra/06-the-basis-elements-of-three-dimensional-space.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/06-the-basis-elements-of-three-dimensional-space.ipynb) |
| [7. Grades and multivectors](../../tutorial/geometric-algebra/07-grades-and-multivectors.md) | [Notebook](geometric-algebra/07-grades-and-multivectors.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/07-grades-and-multivectors.ipynb) |
| [8. The multiplication table of three-dimensional space](../../tutorial/geometric-algebra/08-the-multiplication-table-of-three-dimensional-space.md) | [Notebook](geometric-algebra/08-the-multiplication-table-of-three-dimensional-space.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/08-the-multiplication-table-of-three-dimensional-space.ipynb) |
| [9. Summary](../../tutorial/geometric-algebra/09-summary.md) | [Notebook](geometric-algebra/09-summary.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/09-summary.ipynb) |
| [10. The outer product](../../tutorial/geometric-algebra/10-the-outer-product.md) | [Notebook](geometric-algebra/10-the-outer-product.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/10-the-outer-product.ipynb) |
| [11. The inner products](../../tutorial/geometric-algebra/11-the-inner-products.md) | [Notebook](geometric-algebra/11-the-inner-products.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/11-the-inner-products.ipynb) |
| [12. The reverse](../../tutorial/geometric-algebra/12-the-reverse.md) | [Notebook](geometric-algebra/12-the-reverse.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/12-the-reverse.ipynb) |
| [13. Inverses](../../tutorial/geometric-algebra/13-inverses.md) | [Notebook](geometric-algebra/13-inverses.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/13-inverses.ipynb) |
| [14. Duality](../../tutorial/geometric-algebra/14-duality.md) | [Notebook](geometric-algebra/14-duality.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/14-duality.ipynb) |
| [15. The regressive product](../../tutorial/geometric-algebra/15-the-regressive-product.md) | [Notebook](geometric-algebra/15-the-regressive-product.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/15-the-regressive-product.ipynb) |
| [16. Reflections and rotations](../../tutorial/geometric-algebra/16-reflections-and-rotations.md) | [Notebook](geometric-algebra/16-reflections-and-rotations.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/16-reflections-and-rotations.ipynb) |
| [17. Signature](../../tutorial/geometric-algebra/17-signature.md) | [Notebook](geometric-algebra/17-signature.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/geometric-algebra/17-signature.ipynb) |

## Extensors

The product of two vectors gives a value. Fixing one vector gives a linear map on the other, and the product itself is a map of two arguments.

| Chapter | Source | Run |
| --- | --- | --- |
| [1. Products as maps](../../tutorial/extensors/01-products-as-maps.md) | [Notebook](extensors/01-products-as-maps.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/01-products-as-maps.ipynb) |
| [2. Binding](../../tutorial/extensors/02-binding.md) | [Notebook](extensors/02-binding.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/02-binding.ipynb) |
| [3. Operating on extensors](../../tutorial/extensors/03-operating-on-extensors.md) | [Notebook](extensors/03-operating-on-extensors.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/03-operating-on-extensors.ipynb) |
| [4. Sums of extensors](../../tutorial/extensors/04-sums-of-extensors.md) | [Notebook](extensors/04-sums-of-extensors.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/04-sums-of-extensors.ipynb) |
| [5. Dyads](../../tutorial/extensors/05-dyads.md) | [Notebook](extensors/05-dyads.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/05-dyads.ipynb) |
| [6. Composition](../../tutorial/extensors/06-composition.md) | [Notebook](extensors/06-composition.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/06-composition.ipynb) |
| [7. Solving](../../tutorial/extensors/07-solving.md) | [Notebook](extensors/07-solving.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/07-solving.ipynb) |
| [8. Moving maps](../../tutorial/extensors/08-moving-maps.md) | [Notebook](extensors/08-moving-maps.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/08-moving-maps.ipynb) |
| [9. The adjoint](../../tutorial/extensors/09-the-adjoint.md) | [Notebook](extensors/09-the-adjoint.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/09-the-adjoint.ipynb) |
| [10. The adjugate](../../tutorial/extensors/10-the-adjugate.md) | [Notebook](extensors/10-the-adjugate.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/10-the-adjugate.ipynb) |
| [11. Eigenvalues and singular values](../../tutorial/extensors/11-eigenvalues-and-singular-values.md) | [Notebook](extensors/11-eigenvalues-and-singular-values.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/11-eigenvalues-and-singular-values.ipynb) |
| [12. Trace and contraction](../../tutorial/extensors/12-trace-and-contraction.md) | [Notebook](extensors/12-trace-and-contraction.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/12-trace-and-contraction.ipynb) |
| [13. Higher-order extensors](../../tutorial/extensors/13-higher-order-extensors.md) | [Notebook](extensors/13-higher-order-extensors.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/13-higher-order-extensors.ipynb) |
| [14. Outermorphisms and the determinant](../../tutorial/extensors/14-outermorphisms-and-the-determinant.md) | [Notebook](extensors/14-outermorphisms-and-the-determinant.ipynb) | [Colab](https://colab.research.google.com/github/EelcoHoogendoorn/numga/blob/main/examples/tutorial/extensors/14-outermorphisms-and-the-determinant.ipynb) |
