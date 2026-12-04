import typing
import numpy as np
import dolfinx


def extract_submesh_and_transfer_meshtags(
        mesh: dolfinx.mesh.Mesh,
        meshtags: dolfinx.mesh.MeshTags | typing.Sequence[dolfinx.mesh.MeshTags],
        indices: np.ndarray):
    """
    Given an array of cell indices, extract the submesh and transfer meshtags
    belonging to the parent mesh to the submesh.

    Args:
        mesh: Parent mesh
        meshtags: Instance or sequence of meshtags
        indices: Array of cell indices to extract into a submesh

    Returns:
    The submesh and transferred meshtags with order preserved
    """
    sub_mesh, cell_map, vertex_map, _ = dolfinx.mesh.create_submesh(
        mesh, mesh.topology.dim, indices)

    if not isinstance(meshtags, (tuple, list)):
        meshtags = (meshtags,)
    sub_meshtags = [dolfinx.mesh.transfer_meshtags_to_submesh(
        mt, sub_mesh, vertex_map, cell_map) for mt in meshtags]

    # Entity to cell connectivity is required for writing the meshtags to file
    for mt_dim in set(mt.dim for mt in meshtags):
        sub_mesh.topology.create_connectivity(mt_dim, sub_mesh.topology.dim)

    if len(sub_meshtags) == 1:
        sub_meshtags = sub_meshtags[0]
    return sub_mesh, sub_meshtags
