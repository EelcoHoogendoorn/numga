"""The sparse constrained solve, returning the two fields in their algebraic types."""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import splu

from numga import GATypeError
from numga.extensor import Extensor
from numga.sparse import SparseExtensor


def stokes_solution(stiffness: SparseExtensor, divergence: SparseExtensor,
                    force: Extensor, balance: Extensor) -> tuple[Extensor, Extensor]:
    """The free fluxes and the face pressures balancing viscous resistance under exact facewise flux balance."""
    context = stiffness.cells.context
    Scalar = context.algebra.gatype.scalar()
    one = context.multivector.scalar([1])
    # Pair each force with its scalar flux argument before entering the sparse solve.
    work = Scalar & stiffness.cells
    stiffness_matrix = coo_matrix((np.asarray(work.kernel).reshape(-1), (stiffness.rows, stiffness.columns)),
                   shape=stiffness.shape).tocsc()
    divergence_matrix = coo_matrix((np.asarray(divergence.cells.kernel).reshape(-1),
                    (divergence.rows, divergence.columns)), shape=divergence.shape).tocsc()
    # One pressure is the gauge; the omitted face balance is implied by all the others
    # and the prescribed total boundary flux.
    balance_rows = divergence_matrix[1:]
    system = bmat([[stiffness_matrix, -balance_rows.T], [-balance_rows, None]], format="csc")
    loads = np.asarray((one & force).kernel)[..., 0]
    target = np.asarray(balance.kernel)[..., 0]
    rhs = np.concatenate((loads, -target[..., 1:]), axis=-1)
    solution = splu(system).solve(rhs.reshape(-1, system.shape[0]).T).T.reshape(rhs.shape)
    if context.units:
        flux_unit = force.gatype.unit / stiffness.cells.unit
        expected_balance_unit = divergence.cells.unit * flux_unit
        if balance.gatype.unit != expected_balance_unit:
            raise GATypeError(
                f"balance unit {balance.gatype.unit} does not match divergence * flux unit {expected_balance_unit}"
            )
        pressure_unit = force.gatype.unit / divergence.cells.unit
    else:
        flux_unit, pressure_unit = None, None
    flux = context.multivector.scalar(solution[..., :stiffness.shape[1], None], unit=flux_unit).field()
    pressure = np.concatenate((np.zeros(solution.shape[:-1] + (1,)), solution[..., stiffness.shape[1]:]), axis=-1)
    return flux, context.multivector.scalar(pressure[..., None], unit=pressure_unit).field()
