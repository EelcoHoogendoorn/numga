# 13. Further reading

Two optional pages extend the chapters above with operations that appear in continuum mechanics, geometry and fluid dynamics:

- [Trace and contraction](trace-and-contraction.md): metric-free output–input traces, positional trace syntax on multi-argument maps, and metric contraction of two inputs.
- [Outermorphisms and the determinant](outermorphisms-and-the-determinant.md): extending a map on vectors to oriented areas and volumes, the determinant, and the link between `A.adjugate()` and Cramer's rule.

Applications of extensors run from mechanics and estimation to optics, electromagnetism, relativity and spin dynamics. The [extensor overview](../../docs/extensors.md) shows a selection, each with its picture and the lines of code that carry it, and the [index of examples](../../examples/README.md) lists every runnable example.

Beyond this tutorial, the [documentation index](../../docs/README.md) collects the remaining guides: [extensor syntax and methods](../../docs/extensor_syntax.md), [orientation](../../docs/orientation.md), [fields and sparse maps](../../docs/fields.md), [topologies](../../docs/topology.md), [WebGPU shaders and rendering](../../docs/rendering.md), [conventions](../../docs/conventions.md) and [internals](../../docs/internals.md). For the conceptual motivation behind maps as geometry and metric-free pairings, see [Extensors through multiple lenses](../../articles/multiple_lenses.md) and [Complementarity](../../articles/complementarity.md).

Extensors were introduced in the foundations of geometric calculus, and their main use since has been in mathematical physics, above all in the gauge theory of gravity, where the fields themselves are linear functions of multivectors. The texts below come from that setting: they define extensors and develop their theory for readers already at home in it. Introductory and application-centred texts on extensors have yet to be written; for applications, the examples above are the place to look.

- D. Hestenes and G. Sobczyk, *Clifford Algebra to Geometric Calculus: A Unified Language for Mathematics and Physics*, Reidel, 1984. Extensors are defined in Section 3-10, "Tensors"; extensor fields and their differentials in Section 4-1. [Link](https://math.mit.edu/~dunkel/Teach/18.S996_2022S/books/Hestenes-Sobczyk1984_Book_CliffordAlgebraToGeometricCalc.pdf)
- D. Hestenes, "The design of linear algebra and geometry", *Acta Applicandae Mathematicae* 23, 65–93, 1991. Linear maps, their adjoints and outermorphisms written in geometric algebra.
- C. Doran and A. Lasenby, *Geometric Algebra for Physicists*, Cambridge University Press, 2003. Linear functions of multivectors, their adjoints and outermorphisms, and their use in physics.
- A. Lasenby, C. Doran and S. Gull, "Gravity, gauge theories and geometric algebra", *Philosophical Transactions of the Royal Society A* 356, 487–582, 1998. Gravitation written with linear functions of multivectors as its fields.

---

Previous: [12. Higher-order extensors](12-higher-order-extensors.md) · [Contents](00-introduction.md)
