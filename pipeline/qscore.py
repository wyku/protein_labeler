"""
Q-score physical confidence computation (Pintilie et al., 2020, Nature Methods)

Adapted from https://github.com/jamaliki/qscore
Uses mrcfile for MRC handling and scipy for interpolation.

Reference: Pintilie et al., Nature Methods 17, 328-334 (2020)
"""
import logging
from typing import Tuple
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import interpn
import gemmi # type: ignore

logger = logging.getLogger(__name__)


def _sample_uniformly_on_sphere(sphere_radius: float, num_points: int) -> np.ndarray:
    """Generate random points uniformly distributed on a sphere."""
    points = np.random.randn(num_points, 3)
    points /= np.linalg.norm(points, axis=-1, ord=2, keepdims=True)
    return points * sphere_radius


def _get_reference_gaussian_params(grid: np.ndarray) -> Tuple[float, float]:
    """
    Calculate reference Gaussian parameters based on map statistics.
    
    Returns:
        (reference_gaussian_height, reference_gaussian_offset)
    """
    map_max = np.max(grid)
    map_min = np.min(grid)
    map_mean = np.mean(grid)
    map_std = np.std(grid)
    high_value = min(map_mean + 10 * map_std, map_max)
    low_value = max(map_mean - map_std, map_min)
    reference_gaussian_height = high_value - low_value
    reference_gaussian_offset = low_value
    return reference_gaussian_height, reference_gaussian_offset


def _get_radial_points(atoms: np.ndarray, sphere_radius: float, num_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate radial sampling points around each atom.
    Uses KDTree to ensure points belong to their originating atom (Voronoi principle).
    
    Args:
        atoms: (N, 3) array of atom positions
        sphere_radius: Radius for sampling shell
        num_points: Number of points to sample per shell
    
    Returns:
        radial_points: (N, num_points, 3) array of sampling points
        point_exists: (N, num_points) boolean mask of valid points
    """
    radial_points = np.zeros((len(atoms), num_points, 3))
    point_exists = np.zeros((len(atoms), num_points), dtype=bool)
    
    if len(atoms) == 0:
        return radial_points, point_exists
        
    kdtree = cKDTree(atoms)
    
    for num_try in range(100):
        atoms_left = ~np.all(point_exists, axis=-1)
        num_atoms_left = np.sum(atoms_left)
        
        if num_atoms_left == 0:
            break
            
        sphere_points = _sample_uniformly_on_sphere(
            sphere_radius, num_points * num_atoms_left
        ).reshape((num_atoms_left, num_points, 3))
        sphere_points += atoms[atoms_left, None]
        
        # Check if each sphere point is closest to the atom it originates from
        indices = kdtree.query(sphere_points, k=1, workers=4)[1]
        indices_that_match = indices == np.arange(len(atoms))[atoms_left, None]
        
        if num_try > 3:
            # Sort to prioritize filling empty slots
            sort_idx_pe = np.argsort(~point_exists[atoms_left], axis=1)
            point_exists[atoms_left] = np.take_along_axis(point_exists[atoms_left], sort_idx_pe, axis=1)
            radial_points[atoms_left] = np.take_along_axis(radial_points[atoms_left], sort_idx_pe[..., None], axis=1)
            sort_idx_sp = np.argsort(indices_that_match, axis=1)
            indices_that_match = np.take_along_axis(indices_that_match, sort_idx_sp, axis=1)
            sphere_points = np.take_along_axis(sphere_points, sort_idx_sp[..., None], axis=1)
        
        idxs_to_update = np.nonzero(indices_that_match & ~point_exists[atoms_left])
        radial_points[np.nonzero(atoms_left)[0][idxs_to_update[0]], idxs_to_update[1]] = sphere_points[idxs_to_update[0], idxs_to_update[1]]
        point_exists[np.nonzero(atoms_left)[0][idxs_to_update[0]], idxs_to_update[1]] = True
        
        if np.all(point_exists):
            break
    
    return radial_points, point_exists


def _interpolate_grid_at_points(points: np.ndarray, grid: np.ndarray, 
                                voxel_size: float, global_origin: np.ndarray) -> np.ndarray:
    """
    Interpolate density values at given points using scipy.interpn.
    
    This follows the qscore implementation exactly:
    - grid is in [z, y, x] order (qscore's convention)
    - points are [x, y, z] in Cartesian coordinates
    - Both points and origin are flipped to [z, y, x] for indexing
    
    Args:
        points: (N, 3) array of points in Cartesian coordinates (x, y, z)
        grid: 3D numpy array of density values in [z, y, x] order
        voxel_size: Voxel size in Angstroms
        global_origin: (3,) array of origin coordinates [x_origin, y_origin, z_origin]
    
    Returns:
        Interpolated values at points
    """
    # Grid is [z, y, x], so x, y, z correspond to axis 2, 1, 0
    # interpn expects points in [xi, yi, zi] where xi is axis 0, yi is axis 1, zi is axis 2
    # So we need: xi=z, yi=y, zi=x
    x = np.arange(grid.shape[2])  # x axis
    y = np.arange(grid.shape[1])  # y axis
    z = np.arange(grid.shape[0])  # z axis
    
    # Flip points and origin from [x, y, z] to [z, y, x] to match grid indexing
    points_flipped = np.flip(points, axis=-1)  # [x,y,z] -> [z,y,x]
    origin_flipped = np.flip(global_origin, axis=-1)  # [x,y,z] -> [z,y,x]
    p = (points_flipped - origin_flipped[None]) / voxel_size
    
    return interpn((z, y, x), grid, p, bounds_error=False, fill_value=0.0)


def compute_qscore_per_atom(grid: np.ndarray, global_origin: np.ndarray, voxel_size: float,
                            structure: gemmi.Structure, 
                            ref_gaussian_width: float = 0.6, num_points: int = 8,
                            epsilon: float = 1e-6):
    """
    Compute Q-score for each atom in the structure.
    
    Args:
        grid: 3D numpy array of density values (from mrcfile)
        global_origin: (3,) array of origin coordinates [x_origin, y_origin, z_origin]
        voxel_size: Voxel size in Angstroms
        structure: gemmi.Structure object (already expanded to bio-assembly if needed)
        ref_gaussian_width: Reference Gaussian width (Å), empirically optimal at 0.6
        num_points: Number of valid sampling points retained per radial shell
        epsilon: Small value to avoid division by zero
    
    Returns:
        qscores: dict[(chain_name, res_seq, atom_name) -> float]
        residue_qscores: dict[(chain_name, res_seq) -> float] (residue mean)
    """
    # Collect all atoms from structure
    model = structure[0]
    all_atoms = []
    all_positions = []
    
    for chain in model:
        for residue in chain:
            if residue.name == "HOH":
                continue
            for atom in residue:
                pos = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                all_atoms.append((chain.name, residue.seqid.num, atom.name, pos))
                all_positions.append(pos)
    
    if not all_positions:
        return {}, {}
    
    all_positions = np.array(all_positions)
    num_atoms = len(all_positions)
    
    # Get reference Gaussian parameters
    ref_gaussian_height, ref_gaussian_offset = _get_reference_gaussian_params(grid)
    
    # Calculate Q-score by sampling at multiple radial distances
    # R ranges from 0 to 2.0 Å in 0.1 Å steps (21 points)
    reference_gaussian_values = []
    map_values = []
    
    for R_idx in range(21):
        R = R_idx / 10.0  # 0.0, 0.1, 0.2, ..., 2.0
        
        # Get radial sampling points
        radial_points, point_exists = _get_radial_points(all_positions, R, num_points)
        
        # Reshape for interpolation: (num_atoms * num_points, 3)
        radial_points_flat = radial_points.reshape(-1, 3)
        
        # Interpolate density at all points
        map_values_at_points = _interpolate_grid_at_points(
            radial_points_flat, grid, voxel_size, global_origin
        ).reshape(num_atoms, num_points)
        
        # Mask invalid points
        map_values_at_points = np.where(point_exists, map_values_at_points, 0.0)
        
        map_values.append(map_values_at_points)
        
        # Calculate reference Gaussian value at this radius
        ref_gaussian_value = ref_gaussian_height * np.exp(
            -0.5 * (R / ref_gaussian_width) ** 2
        ) + ref_gaussian_offset
        reference_gaussian_values.append([ref_gaussian_value] * num_atoms)
    
    # Stack into vectors for correlation calculation
    # v_vector: reference Gaussian profile (21 * num_points values per atom)
    ref_values_array = np.array(reference_gaussian_values)  # (21, num_atoms)
    v_vector = np.repeat(ref_values_array, num_points, axis=0).T  # (num_atoms, 21 * num_points)
    
    # u_vector: actual density values (21 * num_points values per atom)
    u_vector = np.stack(map_values, axis=1).reshape(num_atoms, -1)  # (num_atoms, 21 * num_points)
    
    # Normalize
    v_norm = v_vector - np.mean(v_vector, axis=1, keepdims=True)
    u_norm = u_vector - np.mean(u_vector, axis=1, keepdims=True)
    
    # Pearson correlation
    numerator = np.sum(u_norm * v_norm, axis=-1)
    denominator = np.sqrt(
        np.sum(u_norm * u_norm, axis=-1) * np.sum(v_norm * v_norm, axis=-1) + epsilon
    )
    Q = numerator / denominator
    
    # Clip to valid range
    Q = np.clip(Q, -1.0, 1.0)
    
    # Build output dictionaries
    qscores = {}
    residue_atoms = {}
    
    for i, (chain_name, resseq, atomname, _) in enumerate(all_atoms):
        qscores[(chain_name, resseq, atomname)] = float(Q[i])
        
        res_key = (chain_name, resseq)
        if res_key not in residue_atoms:
            residue_atoms[res_key] = []
        residue_atoms[res_key].append(Q[i])
    
    # Residue-level Q-score (mean of atom Q-scores)
    residue_qscores = {k: float(np.mean(v)) for k, v in residue_atoms.items()}
    
    n_atoms_valid = np.sum(Q > -0.9)  # Count atoms with valid Q-scores
    logger.info(f"   Q-score: {n_atoms_valid}/{num_atoms} atoms valid, "
                f"points/shell={num_points}, sigma={ref_gaussian_width}Å")
    
    return qscores, residue_qscores


def compute_qscore_summary(qscores):
    """
    Compute summary statistics for Q-scores.
    """
    if not qscores:
        return {"q_score_mean": 0.0, "q_score_median": 0.0,
                "q_score_std": 0.0, "q_score_q25": 0.0, "q_score_q75": 0.0,
                "q_score_n_atoms": 0}
    
    values = np.array(list(qscores.values()))
    return {
        "q_score_mean": float(np.mean(values)),
        "q_score_median": float(np.median(values)),
        "q_score_std": float(np.std(values)),
        "q_score_q25": float(np.percentile(values, 25)),
        "q_score_q75": float(np.percentile(values, 75)),
        "q_score_n_atoms": len(values),
    }
