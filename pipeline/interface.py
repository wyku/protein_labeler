"""
Module 5b: Interface Detection - Protein-protein interface detection

Functions:
- Detect protein-protein interface residues based on CA-CA cross-chain distances
- Batch query other chains' KDTree for each chain's CA atoms
- If nearest cross-chain CA distance < threshold → interface(1), else non-interface(0)
"""
import logging
import numpy as np
from scipy.spatial import cKDTree
from collections import defaultdict

logger = logging.getLogger(__name__)


def detect_interface(ca_atoms, threshold=5.0):
    """
    Detect protein-protein interface residues

    Algorithm:
    1. Group CA atoms by chain (real Å space)
    2. Build cKDTree for each chain
    3. For each chain's CA atoms, batch query other chains' KDTree
    4. If nearest cross-chain CA distance < threshold → interface(1)

    Args:
        ca_atoms: list of dict, each contains 'coord' (Å coordinates) and 'chain'
        threshold: CA-CA cross-chain distance threshold (Å), default 5.0

    Returns:
        interface_labels: np.array of int, same length as ca_atoms, 1=interface, 0=non-interface
    """
    n_atoms = len(ca_atoms)
    interface_labels = np.zeros(n_atoms, dtype=np.int16)

    if n_atoms == 0:
        return interface_labels

    # Group by chain (record global indices)
    chain_groups = defaultdict(list)
    for i, atom in enumerate(ca_atoms):
        chain_groups[atom['chain']].append(i)

    chain_names = sorted(chain_groups.keys())

    # Single chain, no interface
    if len(chain_names) <= 1:
        logger.info(f"   Interface detection: only {len(chain_names)} chain(s), no cross-chain interface")
        return interface_labels

    # Build KDTree for each chain (real Å coordinates)
    chain_trees = {}
    chain_coords = {}
    for cname in chain_names:
        indices = chain_groups[cname]
        coords = np.array([ca_atoms[i]['coord'] for i in indices])
        chain_coords[cname] = coords
        chain_trees[cname] = cKDTree(coords)

    # For each chain's CA atoms, query nearest distance to all other chains
    n_interface = 0
    for cname in chain_names:
        indices = chain_groups[cname]
        coords = chain_coords[cname]
        other_chains = [c for c in chain_names if c != cname]

        if not other_chains:
            continue

        # For each CA atom in current chain, find cross-chain nearest distance
        min_cross_dist = np.full(len(indices), np.inf)

        for other_name in other_chains:
            other_tree = chain_trees[other_name]
            # Batch query: query all CA atoms in current chain to another chain at once
            dists, _ = other_tree.query(coords, k=1)
            min_cross_dist = np.minimum(min_cross_dist, dists)

        # Mark interface residues
        is_interface = min_cross_dist < threshold
        for local_idx, global_idx in enumerate(indices):
            if is_interface[local_idx]:
                interface_labels[global_idx] = 1
                n_interface += 1

    logger.info(f"   Interface detection: {n_interface}/{n_atoms} CA atoms are interface "
                f"(threshold={threshold}Å, {len(chain_names)} chains)")
    return interface_labels
