from mpi4py import MPI
from petsc4py import PETSc
import numpy as np
import dolfinx.fem.petsc
import ufl

from sz import model, solvers


def print0(*args):
    PETSc.Sys.Print(" ".join(map(str, args)))


sz_data = model.SZData()
Labels = model.Labels


def all_cells(mesh: dolfinx.mesh.Mesh) -> np.ndarray:
    """
    Indices of all cells, owned and ghosted, on this process.
    """
    cell_imap = mesh.topology.index_map(mesh.topology.dim)
    return np.arange(cell_imap.size_local + cell_imap.num_ghosts,
                     dtype=np.int32)

# Read meshes and partition over all processes
with dolfinx.io.XDMFFile(MPI.COMM_WORLD, "subduction_zone.xdmf", "r") as fi:
    mesh = fi.read_mesh(
        name="zone", ghost_mode=dolfinx.mesh.GhostMode.none)
    mesh.topology.create_connectivity(mesh.topology.dim - 1, 0)
    mesh.topology.create_connectivity(
        mesh.topology.dim - 1, mesh.topology.dim)
    facet_tags = fi.read_meshtags(mesh, name="zone_facets")
    cell_tags = fi.read_meshtags(mesh, name="zone_cells")

    wedge_mesh = fi.read_mesh(
        name="wedge", ghost_mode=dolfinx.mesh.GhostMode.none)
    wedge_mesh.topology.create_connectivity(wedge_mesh.topology.dim - 1, 0)
    wedge_mesh.topology.create_connectivity(
        wedge_mesh.topology.dim - 1, wedge_mesh.topology.dim)
    wedge_facet_tags = fi.read_meshtags(wedge_mesh, name="wedge_facets")

    slab_mesh = fi.read_mesh(
        name="slab", ghost_mode=dolfinx.mesh.GhostMode.none)
    slab_mesh.topology.create_connectivity(slab_mesh.topology.dim - 1, 0)
    slab_mesh.topology.create_connectivity(
        slab_mesh.topology.dim - 1, slab_mesh.topology.dim)
    slab_facet_tags = fi.read_meshtags(slab_mesh, name="slab_facets")

# Set up the Stokes and Heat problems in the full zone and its subdomains
p_order = 2
tdim = mesh.topology.dim
stokes_problem_wedge = solvers.Stokes(wedge_mesh, wedge_facet_tags, p_order)
stokes_problem_slab = solvers.Stokes(slab_mesh, slab_facet_tags, p_order)
heat_problem = solvers.Heat(mesh, cell_tags, facet_tags, p_order)

# Define depth as a measure of distance from the surface
match tdim:
    case 2:
        def depth(x):
            return -x[1]
    case 3:
        def depth(x):
            return -x[2]

def stokes_problem_dof_report(problem):
    u_dofs = problem.V.dofmap.index_map.size_global \
                 * problem.V.dofmap.index_map_bs
    p_dofs = problem.Q.dofmap.index_map.size_global
    return f"velocity DoFs: {u_dofs:,} pressure DoFs: {p_dofs:,}"

print0(f"Wedge {stokes_problem_dof_report(stokes_problem_wedge)}")
print0(f"Slab {stokes_problem_dof_report(stokes_problem_slab)}")
print0(f"Temperature DoFs: {heat_problem.S.dofmap.index_map.size_global:,}")

# Initialise solution variables
uh_wedge = dolfinx.fem.Function(stokes_problem_wedge.V)
uh_slab = dolfinx.fem.Function(stokes_problem_slab.V)
Th = dolfinx.fem.Function(heat_problem.S)
Th.interpolate(lambda x: np.full_like(x[0], sz_data.Ts))
Th.name = "T"
uh_wedge.name = "u"

# Interpolation data to transfer the velocity on wedge/slab to the full mesh
V_full = dolfinx.fem.functionspace(mesh, ("DG", p_order, (mesh.geometry.dim,)))
uh_full = dolfinx.fem.Function(V_full, name="u_full")

wedge_cells = cell_tags.indices[cell_tags.values == Labels.wedge]
uh_wedge2full_interp_data = dolfinx.fem.create_interpolation_data(
    uh_full.function_space, uh_wedge.function_space, wedge_cells)

slab_cells = cell_tags.indices[cell_tags.values == Labels.slab]
uh_slab2full_interp_data = dolfinx.fem.create_interpolation_data(
    uh_full.function_space, uh_slab.function_space, slab_cells)

# Interpolation data to transfer the full zone temperature to the wedge mesh
S_wedge = dolfinx.fem.functionspace(wedge_mesh, ("Lagrange", p_order))
Th_wedge = dolfinx.fem.Function(S_wedge, name="T_wedge")
wedge_mesh_cells = all_cells(wedge_mesh)
Th_full2wedge_interp_data = dolfinx.fem.create_interpolation_data(
    Th_wedge.function_space, Th.function_space, wedge_mesh_cells)
Th_wedge.interpolate_nonmatching(
    Th, wedge_mesh_cells, Th_full2wedge_interp_data)
Th_wedge.x.scatter_forward()

S_slab = dolfinx.fem.functionspace(slab_mesh, ("Lagrange", p_order))
Th_slab = dolfinx.fem.Function(S_slab, name="T_slab")
slab_mesh_cells = all_cells(slab_mesh)
Th_full2slab_interp_data = dolfinx.fem.create_interpolation_data(
    Th_slab.function_space, Th.function_space, slab_mesh_cells)
Th_slab.interpolate_nonmatching(
    Th, slab_mesh_cells, Th_full2slab_interp_data)
Th_slab.x.scatter_forward()

# Initialise the solvers generating underlying matrices, vectors and KSPs.
# The tangential velocity approximation for the BCs updates ghosts after
# solving the projection inside solvers.tangent_approximation
if use_coupling_depth := False:
    d_couple = dolfinx.fem.Constant(
        wedge_mesh, np.array(80.0, dtype=np.float64))
    d_fullcouple = dolfinx.fem.Constant(
        wedge_mesh, np.array(d_couple + 3.0, dtype=np.float64))
else:
    d_couple, d_fullcouple = None, None

tau = ufl.as_vector((0, -1) if tdim == 2 else (0, 0, -1))
wedge_u_conv = dolfinx.fem.Constant(wedge_mesh, sz_data.u_conv)
wedge_interface_tangent = solvers.steepest_descent(
        stokes_problem_wedge.V, tau, couple_depth=d_couple,
    full_couple_depth=d_fullcouple, depth=depth)
slab_tangent_wedge = solvers.facet_local_projection(
    stokes_problem_wedge.V, wedge_facet_tags, Labels.slab_wedge,
    wedge_u_conv * wedge_interface_tangent)

slab_u_conv = dolfinx.fem.Constant(slab_mesh, sz_data.u_conv)
slab_interface_tangent = solvers.steepest_descent(stokes_problem_slab.V, tau)
slab_tangent_slab = solvers.facet_local_projection(
    stokes_problem_slab.V, slab_facet_tags,
    [Labels.slab_wedge, Labels.slab_plate],
    slab_u_conv * slab_interface_tangent)

eta_wedge_is_linear = True
eta_wedge = model.create_viscosity_isoviscous()
eta_slab_is_linear = True
eta_slab = model.create_viscosity_isoviscous()
stokes_problem_wedge.init(uh_wedge, Th_wedge, eta_wedge, slab_tangent_wedge,
                          use_iterative_solver=False)
stokes_problem_slab.init(uh_slab, Th_slab, eta_slab, slab_tangent_slab,
                         use_iterative_solver=False)

slab_inlet_temp = lambda x: model.slab_inlet_temp(
    x, sz_data, depth, sz_data.age_slab)
overriding_side_temp = lambda x: sz_data.overriding_side_temp(
    x, sz_data, depth)
heat_problem.init(uh_full, sz_data, depth, slab_inlet_temp,
                  overriding_side_temp, use_iterative_solver=False)

# Useful initial guess for strainrate dependent viscosities
if tdim == 2:
    gkb_wedge_flow_ = lambda x: model.gkb_wedge_flow(x, sz_data.plate_thickness)
    uh_full.interpolate(gkb_wedge_flow_, cells0=wedge_cells)
    uh_full.x.scatter_forward()
    uh_wedge.interpolate(gkb_wedge_flow_)
    uh_wedge.x.scatter_forward()
else:
    uh_wedge.interpolate(lambda x: (x[0], x[1], x[2]))
    uh_wedge.x.scatter_forward()

# Compare temperature difference between Picard iterations
Th0 = dolfinx.fem.Function(Th.function_space)
Th0.x.array[:] = Th.x.array

for picard_it in range(max_picard_its := 25):
    # Solve Stokes and interpolate velocity approximation into full geometry
    if (not eta_wedge_is_linear) or (picard_it == 0):
        print0("Solving wedge problem")
        stokes_problem_wedge.assemble_stokes_system()
        stokes_problem_wedge.solve_stokes_system(uh_wedge)
        uh_full.interpolate_nonmatching(
            uh_wedge, wedge_cells, uh_wedge2full_interp_data)

    if (not eta_slab_is_linear) or (picard_it == 0):
        print0("Solving slab problem")
        stokes_problem_slab.assemble_stokes_system()
        stokes_problem_slab.solve_stokes_system(uh_slab)
        uh_full.interpolate_nonmatching(
            uh_slab, slab_cells, uh_slab2full_interp_data)
    uh_full.x.scatter_forward()

    # Solve temperature
    print0("Solving heat problem")
    heat_problem.assemble_temperature_system()
    heat_problem.solve_temperature_system(Th)

    # Check convergence
    Th_l2 = Th.x.petsc_vec.norm(PETSc.NormType.NORM_2)
    T_diff = (Th.x.petsc_vec - Th0.x.petsc_vec).norm(
        PETSc.NormType.NORM_2) / Th_l2
    print0(f"Picard it {picard_it: {int(np.ceil(np.log10(max_picard_its)))}d}:"
           f" T_diff = {T_diff:.3e}")

    if T_diff < (picard_tol := 1e-4):
        break

    # Interpolate temperature approximation into wedge geometry
    Th_wedge.interpolate_nonmatching(
        Th, wedge_mesh_cells, Th_full2wedge_interp_data)
    Th_wedge.x.scatter_forward()
    Th_slab.interpolate_nonmatching(
        Th, slab_mesh_cells, Th_full2slab_interp_data)
    Th_slab.x.scatter_forward()
    Th0.x.array[:] = Th.x.array

# Evaluate T at point of interest (poi)
tree = dolfinx.geometry.bb_tree(mesh, mesh.geometry.dim)
poi = np.array([60.0, -60.0, 0], np.float64)
cell_candidates = dolfinx.geometry.compute_collisions_points(tree, poi)
cell_collided = dolfinx.geometry.compute_colliding_cells(
    mesh, cell_candidates, poi).links(0)

T_pt = None
if len(cell_collided) > 0:
    T_pt = Th.eval(
        poi, cell_collided[0])[0] - 273.15
T_pt = mesh.comm.gather(T_pt, root=0)

if mesh.comm.rank == 0:
    print(f"T_pt = {[T_val for T_val in T_pt if T_val is not None]} C",
          flush=True)

with dolfinx.io.VTXWriter(mesh.comm, "temperature.bp", Th, engine="BP4") as f:
    f.write(0.0)
with dolfinx.io.VTXWriter(mesh.comm, "velocity_wedge.bp", uh_wedge, engine="BP4") as f:
    f.write(0.0)
with dolfinx.io.VTXWriter(mesh.comm, "velocity_slab.bp", uh_slab, engine="BP4") as f:
    f.write(0.0)
with dolfinx.io.VTXWriter(mesh.comm, "velocity.bp", uh_full, engine="BP4") as f:
    f.write(0.0)
