import enum
import typing
import numpy as np

from petsc4py import PETSc
import dolfinx
import ufl


def derivative_block(
        F: ufl.Form | typing.Sequence[ufl.Form],
        u: ufl.Coefficient | typing.Sequence[ufl.Coefficient],
        du: typing.Optional[
            ufl.Coefficient | typing.Sequence[ufl.Coefficient]] = None,
        coefficient_derivatives: typing.Optional[
            typing.Dict[ufl.Coefficient, ufl.core.expr.Expr]] = None):
    """
    Parameters
    ----------
    F
        Block residual formulation
    u
        Ordered solution functions
    du
        Ordered trial functions
    coefficient_derivatives
        Prescribed derivative map

    Returns
    -------
    Block matrix corresponding to the ordered components of the
    Gateaux/Frechet derivative.
    """
    if isinstance(F, ufl.Form):
        return ufl.derivative(F, u, du, coefficient_derivatives)

    if not isinstance(F, (list, tuple)):
        raise TypeError("Expecting F to be a list of Forms. Found: %s"
                        % str(F))

    if not isinstance(u, (list, tuple)):
        raise TypeError("Expecting u to be a list of Coefficients. Found: %s"
                        % str(u))

    if du is not None:
        if not isinstance(du, (list, tuple)):
            raise TypeError("Expecting du to be a list of Arguments. Found: %s"
                            % str(u))

    import itertools
    from ufl.algorithms.apply_derivatives import apply_derivatives
    from ufl.algorithms.apply_algebra_lowering import apply_algebra_lowering

    m, n = len(u), len(F)

    if du is None:
        du = [None] * m

    J = [[None for _ in range(m)] for _ in range(n)]

    for (i, j) in itertools.product(range(n), range(m)):
        gateaux_derivative = ufl.derivative(F[i], u[j], du[j],
                                            coefficient_derivatives)
        gateaux_derivative = apply_derivatives(
            apply_algebra_lowering(gateaux_derivative))
        if gateaux_derivative.empty():
            gateaux_derivative = None
        J[i][j] = gateaux_derivative

    return J


class MatrixType(enum.Enum):
    monolithic = enum.auto()
    block = enum.auto()
    nest = enum.auto()

    def is_block_type(self):
        return self is not MatrixType.monolithic

    @property
    def petsc_kind(self):
        """
        The `kind` argument used by `dolfinx.fem.petsc` to create matrices
        and vectors of this type.
        """
        return {MatrixType.monolithic: None,
                MatrixType.block: "mpi",
                MatrixType.nest: "nest"}[self]


def build_symmetric_gradient_nullspace(
        V: dolfinx.fem.FunctionSpace) -> PETSc.NullSpace:
    """
    Create an orthonormalized sequence of vectors spanning the nullspace of
    the symmetric gradient operator, i.e., the rigid body modes.

    Args:
        V: Appropriate vector function space

    Returns:
    Nullspace for use with PETSc
    """
    mesh = V.mesh
    if mesh.geometry.dim == 3:
        nullspace_lmbdas = [lambda x: np.vstack((np.ones_like(x[0]),
                                                np.zeros_like(x[0]),
                                                np.zeros_like(x[0]))),
                           lambda x: np.vstack((np.zeros_like(x[0]),
                                                np.ones_like(x[0]),
                                                np.zeros_like(x[0]))),
                           lambda x: np.vstack((np.zeros_like(x[0]),
                                                np.zeros_like(x[0]),
                                                np.ones_like(x[0]))),
                           lambda x: np.vstack(
                               (-x[1], x[0], np.zeros_like(x[0]))),
                           lambda x: np.vstack(
                               (x[2], np.zeros_like(x[0]), -x[0])),
                           lambda x: np.vstack(
                               (np.zeros_like(x[0]), -x[2], x[1]))]
    elif mesh.geometry.dim == 2:
        nullspace_lmbdas = [lambda x: np.vstack((np.ones_like(x[0]),
                                                np.zeros_like(x[0]))),
                           lambda x: np.vstack((np.zeros_like(x[0]),
                                                np.ones_like(x[0]))),
                           lambda x: np.vstack((-x[1], x[0]))]

    rbms = [dolfinx.fem.Function(V) for _ in range(mesh.geometry.dim + 1)]
    for rbm, null_spc_lmbda in zip(rbms, nullspace_lmbdas):
        rbm.interpolate(null_spc_lmbda)

    dolfinx.la.orthonormalize([rbm.x for rbm in rbms])
    return PETSc.NullSpace().create(vectors=[rbm.x.petsc_vec for rbm in rbms])
