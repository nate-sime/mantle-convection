import typing

import numpy as np
import ufl
import dolfinx
import dolfinx.fem.petsc


def create_bc_geo_marker(V: dolfinx.fem.FunctionSpace,
                         marker: typing.Callable[[np.ndarray], np.ndarray],
                         value: dolfinx.fem.Function,
                         tdim: typing.Optional[int] = None):
    if isinstance(V, (tuple, list)):
        mesh = V[0].mesh
    else:
        mesh = V.mesh

    if tdim is None:
        tdim = mesh.topology.dim - 1

    facets = dolfinx.mesh.locate_entities_boundary(
        mesh, dim=tdim, marker=marker)
    dofs = dolfinx.fem.locate_dofs_topological(V, tdim, facets)
    if isinstance(V, (tuple, list)):
        bc = dolfinx.fem.dirichletbc(value, dofs, V[0])
    else:
        bc = dolfinx.fem.dirichletbc(value, dofs, V)
    return bc


def create_nonlinear_problem(
        F: ufl.Form, u: dolfinx.fem.Function, J: ufl.Form,
        bcs: typing.Sequence[dolfinx.fem.DirichletBC],
        petsc_options_prefix: str, max_it: int,
        rtol: float = 1e-14, atol: float = 1e-14,
        extra_opts: typing.Optional[dict] = None) \
        -> dolfinx.fem.petsc.NonlinearProblem:
    """Create a SNES backed nonlinear problem using a direct linear solver.

    Args:
        F: Residual formulation
        u: Solution variable
        J: Jacobian formulation
        bcs: Dirichlet boundary conditions
        petsc_options_prefix: Unique PETSc options prefix
        max_it: Maximum number of SNES iterations
        rtol: SNES relative tolerance
        atol: SNES absolute tolerance
        extra_opts: Additional PETSc options applied to the SNES

    Returns:
        Nonlinear problem with underlying SNES solver
    """
    petsc_options = {
        "snes_max_it": max_it,
        "snes_rtol": rtol,
        "snes_atol": atol,
        "pc_type": "lu",
        "pc_factor_mat_solver_type": "mumps",
    }
    if extra_opts is not None:
        petsc_options.update(extra_opts)
    return dolfinx.fem.petsc.NonlinearProblem(
        F, u, J=J, bcs=bcs, petsc_options_prefix=petsc_options_prefix,
        petsc_options=petsc_options)
