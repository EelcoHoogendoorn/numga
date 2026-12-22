# Documentation

This directory holds the illustrated extensor overview and technical reference pages for numga. For step-by-step primers, see the sibling [tutorials](../tutorial/README.md); for conceptual essays, see the [articles](../articles/README.md); and for runnable models across geometry and physics, see the [examples](../examples/README.md).

## Overview and primers

* [An introduction to extensors](extensors.md): an illustrated gallery of extensors across geometry, estimation, mechanics, optics, electromagnetism, relativity, quantum physics and thermodynamics.
* [Geometric algebra tutorial](../tutorial/geometric-algebra/00-introduction.md): a step-by-step primer in `tutorial/` for readers new to geometric algebra.
* [Extensors tutorial](../tutorial/extensors/00-introduction.md): a step-by-step primer in `tutorial/` building multilinear maps, adjoints, adjugates and solvers from algebraic products.

## Reference

* [Extensor syntax and methods](extensor_syntax.md): setup, inspection, partial binding, composition, batching, frame transport and solvers.
* [Orientation in numga](orientation.md): how intrinsic (`-`) and extrinsic (`+`) orientations are constructed, derived, propagated and statically checked.
* [Conventions](conventions.md): the defining identities for products, duals, norms, maps, forms and solvers.
* [Fields and field maps](fields.md): coupled site axes, dense and sparse field maps, JAX field derivatives and graded cochains (`MultiChain`, `ChainMap`).
* [Topologies](topology.md): combinatorial `Simplicial`, `Cubical` and `Dual` topologies with incidence, boundary, coboundary, subset and refinement operators.
* [WebGPU shaders and rendering](rendering.md): algebraic cameras, 2D marks, 3D scenes and custom WGSL compute shaders.
* [Internals](internals.md): memory layout, exact symbolic tables, binding and dispatch caches, backends, sparse site storage and compact custom extensors.
