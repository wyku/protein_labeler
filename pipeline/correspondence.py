"""
Module 5: Correspondence Labeling V3 - Voxel correspondence annotation

V3 core changes:
- CA-only annotation paradigm: most semantic labels only at CA atom positions to reduce noise
- Three KDTree groups:
  - tree_all (all protein atoms) → label_segment, label_atom
  - tree_ca (CA atoms only) → label_aa, label_ss, label_chain, label_domain, label_interface
  - tree_backbone (CA/C/N/O/CB) → label_qscore
- 8 label channels + mol_map
- Protein-focused: removed RNA/DNA/glycan/ligand labels
- Voronoi off by default
- Q-score replaces Gaussian decay confidence
- Domain/Interface new labels
"""
import os
import json
import logging
import math
import numpy as np
import gemmi # type: ignore
import mrcfile # type: ignore

from pipeline.bio_assembly import expand_to_assembly
from pipeline.interface import detect_interface

logger = logging.getLogger(__name__)

# === V3 amino acid labels (1-20) ===
STANDARD_AA = {
    'ALA': 1, 'ARG': 2, 'ASN': 3, 'ASP': 4, 'CYS': 5,
    'GLN': 6, 'GLU': 7, 'GLY': 8, 'HIS': 9, 'ILE': 10,
    'LEU': 11, 'LYS': 12, 'MET': 13, 'PHE': 14, 'PRO': 15,
    'SER': 16, 'THR': 17, 'TRP': 18, 'TYR': 19, 'VAL': 20
}

# === V3 atom type labels (reordered: CA prioritized) ===
ATOM_TYPES = {'CA': 1, 'C': 2, 'N': 3, 'O': 4, 'CB': 5}  # Other=0 (default)

# === V3 secondary structure labels (renumbered) ===
SS_LABELS = {'helix': 1, 'strand': 2, 'coil': 3}

# === Backbone atom set (for tree_backbone) ===
BACKBONE_ATOMS = {'CA', 'C', 'N', 'O', 'CB'}


def coord_to_index(coord, origin, voxel_size):
    """Convert coordinate to voxel index (using formula from reference code)."""
    return int(math.ceil(math.floor(coord - origin) / voxel_size))


class CorrespondenceLabeler:
    """V3 voxel correspondence labeling - three KDTree + CA-only paradigm"""

    def __init__(self, config):
        self.config = config
        corr_cfg = config['correspondence']
        # Interface detection config
        iface_cfg = corr_cfg.get('interface', {})
        self.interface_threshold = iface_cfg.get('distance_threshold', 5.0)
        # Bio assembly config
        bio_cfg = config.get('bio_assembly', {})
        self.bio_assembly_enabled = bio_cfg.get('enabled', True)
        self.assembly_id = bio_cfg.get('assembly_id', '1')
        self.max_chains = bio_cfg.get('max_chains', 200)

    def _build_ss_map_expanded(self, orig_structure, expanded_structure):
        """
        Build SS mapping for expanded structure

        Strategy: first read SS info from original structure (by residue number),
        then apply to expanded chains using residue number matching
        """
        # Get SS from original structure (by residue number)
        orig_ss_by_seq = {}
        try:
            for helix in orig_structure.helices:
                start_n = helix.start.res_id.seqid.num
                end_n = helix.end.res_id.seqid.num
                for n in range(start_n, end_n + 1):
                    orig_ss_by_seq[n] = 'helix'

            for sheet in orig_structure.sheets:
                for strand in sheet.strands:
                    start_n = strand.start.res_id.seqid.num
                    end_n = strand.end.res_id.seqid.num
                    for n in range(start_n, end_n + 1):
                        orig_ss_by_seq[n] = 'strand'
        except Exception as e:
            logger.warning(f"  Original structure SS read failed: {e}")

        # Apply same SS mapping to all expanded chains
        ss_map = {}
        model = expanded_structure[0]
        for chain in model:
            for residue in chain:
                seq_num = residue.seqid.num
                ss_type = orig_ss_by_seq.get(seq_num, 'coil')
                ss_map[(chain.name, seq_num)] = ss_type

        n_helix = sum(1 for v in ss_map.values() if v == 'helix')
        n_strand = sum(1 for v in ss_map.values() if v == 'strand')
        n_coil = sum(1 for v in ss_map.values() if v == 'coil')
        logger.info(f"   Secondary structure: {n_helix} helix, {n_strand} strand, {n_coil} coil")

        return ss_map

    def _build_ss_map(self, structure):
        """Build secondary structure mapping table (non-expanded scenario)"""
        ss_map = {}
        model = structure[0]

        # Default coil
        for chain in model:
            for residue in chain:
                ss_map[(chain.name, residue.seqid.num)] = 'coil'

        try:
            for helix in structure.helices:
                cname = helix.start.chain_name
                start_n = helix.start.res_id.seqid.num
                end_n = helix.end.res_id.seqid.num
                for n in range(start_n, end_n + 1):
                    ss_map[(cname, n)] = 'helix'

            for sheet in structure.sheets:
                for strand in sheet.strands:
                    cname = strand.start.chain_name
                    start_n = strand.start.res_id.seqid.num
                    end_n = strand.end.res_id.seqid.num
                    for n in range(start_n, end_n + 1):
                        ss_map[(cname, n)] = 'strand'

            n_helix = sum(1 for v in ss_map.values() if v == 'helix')
            n_strand = sum(1 for v in ss_map.values() if v == 'strand')
            n_coil = sum(1 for v in ss_map.values() if v == 'coil')
            logger.info(f"   Secondary structure: {n_helix} helix, {n_strand} strand, {n_coil} coil")
        except Exception as e:
            logger.warning(f"  Secondary structure read failed: {e}")

        return ss_map

    def _parse_structure(self, cif_path):
        """
        Parse structure file, extract three atom groups (protein residues only)

        Returns:
            all_atoms: all protein atoms → tree_all (segment, atom)
            ca_atoms: CA atoms only → tree_ca (aa, ss, chain, domain, interface)
            backbone_atoms: CA/C/N/O/CB → tree_backbone (qscore)
            ss_map: secondary structure mapping
            chain_ids: sorted chain ID list
        """
        orig_st = gemmi.read_structure(cif_path)
        orig_st.setup_entities()

        # Bio assembly expansion
        if self.bio_assembly_enabled:
            expanded_st = expand_to_assembly(
                orig_st,
                assembly_id=self.assembly_id,
                max_chains=self.max_chains
            )
            ss_map = self._build_ss_map_expanded(orig_st, expanded_st)
        else:
            expanded_st = orig_st.clone()
            ss_map = self._build_ss_map(expanded_st)

        model = expanded_st[0]
        all_atoms = []
        ca_atoms = []
        backbone_atoms = []
        chain_ids = set()

        for chain in model:
            chain_ids.add(chain.name)
            for residue in chain:
                if residue.name == "HOH":
                    continue

                # V3: protein residues only
                info = gemmi.find_tabulated_residue(residue.name)
                if info.kind != gemmi.ResidueKind.AA:
                    continue

                aa_type = STANDARD_AA.get(residue.name, 0)

                for atom in residue:
                    coord = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
                    atom_type = ATOM_TYPES.get(atom.name, 0)  # 0=Other (background)

                    atom_dict = {
                        'coord': coord,
                        'atom_name': atom.name,
                        'atom_type': atom_type,
                        'aa_type': aa_type,
                        'residue_name': residue.name,
                        'residue_seq': residue.seqid.num,
                        'chain': chain.name,
                    }

                    # All protein atoms → tree_all
                    all_atoms.append(atom_dict)

                    # CA atoms → tree_ca
                    if atom.name == 'CA':
                        ca_atoms.append(atom_dict)

                    # Backbone atoms → tree_backbone
                    if atom.name in BACKBONE_ATOMS:
                        backbone_atoms.append(atom_dict)

        logger.info(f"   Protein atoms: all={len(all_atoms)}, CA={len(ca_atoms)}, "
                    f"backbone={len(backbone_atoms)}, chains={len(chain_ids)}")

        return all_atoms, ca_atoms, backbone_atoms, ss_map, sorted(chain_ids)

    def _load_qscores(self, entry_dir):
        """
        Load per-atom Q-scores (Phase 1 output)

        Returns:
            qscore_data: dict, key="{chain}_{resseq}_{atomname}" → float
        """
        qscore_path = os.path.join(entry_dir, "qscores.json")
        if not os.path.exists(qscore_path):
            logger.warning(f"  qscores.json not found, label_qscore will be all zeros")
            return {}
        with open(qscore_path) as f:
            return json.load(f)

    def _load_domain_assignment(self, entry_dir):
        """
        Load domain segmentation results (Phase 2 output)

        Returns:
            domain_data: dict, key="{chain}_{resseq}" → domain_id
        """
        domain_path = os.path.join(entry_dir, "domain_assignment.json")
        if not os.path.exists(domain_path):
            logger.warning(f"  domain_assignment.json not found, label_domain will be all zeros")
            return {}
        with open(domain_path) as f:
            data = json.load(f)
        return data.get("domains", {})

    def _save_label_grid(self, data, ref_mrc, output_path):
        """Save label data as MRC format (preserve coordinate system) using mrcfile"""
        with mrcfile.new(output_path, overwrite=True) as mrc_out:
            mrc_out.set_data(data.astype(np.float32))
            # Copy header info from reference
            mrc_out.voxel_size = ref_mrc.voxel_size
            mrc_out.header.origin = ref_mrc.header.origin
            mrc_out.header.cella = ref_mrc.header.cella
            mrc_out.header.cellb = ref_mrc.header.cellb

    def _atom_to_voxel(self, atoms_list, nz, ny, nx, x_origin, y_origin, z_origin, x_voxel, y_voxel, z_voxel):
        """
        Convert atom coordinates to nearest voxel index using math (not gemmi).

        Each atom maps to exactly one voxel (rounded to nearest grid point).

        Args:
            atoms_list: list of atom dictionaries
            nz, ny, nx: grid dimensions (z, y, x)
            x_origin, y_origin, z_origin: origin coordinates
            x_voxel, y_voxel, z_voxel: voxel sizes
        Returns:
            voxel_idx: (N, 3) int array, each row is (iz, jy, kx) grid index
        """
        n = len(atoms_list)
        if n == 0:
            return np.zeros((0, 3), dtype=int)

        voxel_idx = np.zeros((n, 3), dtype=int)
        for i, a in enumerate(atoms_list):
            coord = a['coord']
            # coord is [x, y, z]
            iz = coord_to_index(coord[2], z_origin, z_voxel)  # z -> iz
            jy = coord_to_index(coord[1], y_origin, y_voxel)  # y -> jy
            kx = coord_to_index(coord[0], x_origin, x_voxel)  # x -> kx
            
            # Clip to valid range
            iz = max(0, min(iz, nz - 1))
            jy = max(0, min(jy, ny - 1))
            kx = max(0, min(kx, nx - 1))
            
            voxel_idx[i] = [iz, jy, kx]

        return voxel_idx

    def label_voxels(self, entry_dir):
        """
        V3 voxel labeling - point annotation paradigm

        Each atom directly maps to its voxel, annotating only that single voxel.
        No longer searches for "signal voxels" for nearest neighbor matching.

        Three atom groups are labeled separately:
        - all_atoms → label_segment (0/1), label_atom (atom type)
        - ca_atoms → label_aa, label_ss, label_chain, label_domain, label_interface
        - backbone_atoms → label_qscore

        Outputs 8 label channels:
        1. label_segment.mrc: protein/background (0/1)
        2. label_atom.mrc: atom type (CA=1,C=2,N=3,O=4,CB=5,Other=6)
        3. label_aa.mrc: amino acid type (1-20), CA-only
        4. label_ss.mrc: secondary structure (Helix=1,Sheet=2,Coil=3), CA-only
        5. label_qscore.mrc: Q-score confidence (float), backbone atoms
        6. label_chain.mrc: chain ID (1-N), CA-only
        7. label_domain.mrc: domain ID (1-M), CA-only
        8. label_interface.mrc: interface label (0/1), CA-only
        """
        map_path = os.path.join(entry_dir, "map_normalized.mrc")
        model_path = os.path.join(entry_dir, "model.cif")

        if not os.path.exists(map_path) or not os.path.exists(model_path):
            logger.warning(f"Skip {entry_dir}: missing files")
            return None

        # Load density map with mrcfile
        with mrcfile.open(map_path, mode='r') as mrc:
            data = mrc.data[:]
            nz, ny, nx = data.shape  # mrcfile returns (z, y, x)
            voxel_size = mrc.voxel_size
            origin = mrc.header.origin
            
            x_voxel = voxel_size['x']
            y_voxel = voxel_size['y']
            z_voxel = voxel_size['z']
            x_origin = origin['x']
            y_origin = origin['y']
            z_origin = origin['z']

        logger.info(f"   Grid: ({nx},{ny},{nz}), spacing: ({x_voxel:.3f}Å), origin: ({x_origin},{y_origin},{z_origin})")

        # Parse structure → three atom groups
        all_atoms, ca_atoms, backbone_atoms, ss_map, chain_ids = \
            self._parse_structure(model_path)

        if not all_atoms:
            logger.warning(f"  No protein atom information")
            return None

        chain_to_num = {c: i + 1 for i, c in enumerate(chain_ids)}

        # Load dependency data
        qscore_data = self._load_qscores(entry_dir)
        domain_data = self._load_domain_assignment(entry_dir)

        # Interface detection (in real Å coordinate space)
        interface_labels = detect_interface(ca_atoms, threshold=self.interface_threshold)

        # === Atom coordinates → voxel index (one voxel per atom) ===
        vox_all = self._atom_to_voxel(all_atoms, nz, ny, nx, x_origin, y_origin, z_origin, x_voxel, y_voxel, z_voxel)
        vox_ca = self._atom_to_voxel(ca_atoms, nz, ny, nx, x_origin, y_origin, z_origin, x_voxel, y_voxel, z_voxel)
        vox_bb = self._atom_to_voxel(backbone_atoms, nz, ny, nx, x_origin, y_origin, z_origin, x_voxel, y_voxel, z_voxel)

        # === Initialize 8 label channels ===
        label_segment = np.zeros((nz, ny, nx), dtype=np.int16)
        label_atom = np.zeros((nz, ny, nx), dtype=np.int16)
        label_aa = np.zeros((nz, ny, nx), dtype=np.int16)
        label_ss = np.zeros((nz, ny, nx), dtype=np.int16)
        label_qscore = np.zeros((nz, ny, nx), dtype=np.float32)
        label_chain = np.zeros((nz, ny, nx), dtype=np.int16)
        label_domain = np.zeros((nz, ny, nx), dtype=np.int16)
        label_interface = np.zeros((nz, ny, nx), dtype=np.int16)

        # === 1. all_atoms → label_segment + label_atom ===
        atom_types_all = np.array([a['atom_type'] for a in all_atoms], dtype=np.int16)
        vi, vj, vk = vox_all[:, 0], vox_all[:, 1], vox_all[:, 2]
        label_segment[vi, vj, vk] = 1
        label_atom[vi, vj, vk] = atom_types_all

        # Count unique voxels (multiple atoms may map to same voxel)
        n_segment = int(label_segment.sum())
        logger.info(f"   label_segment/atom: {n_segment} voxels "
                    f"(atoms={len(all_atoms)}, unique voxels={n_segment})")

        # === 2. ca_atoms → label_aa + label_ss + label_chain + label_domain + label_interface ===
        if ca_atoms:
            aa_types_ca = np.array([a['aa_type'] for a in ca_atoms], dtype=np.int16)
            ss_types_ca = np.array([
                SS_LABELS.get(ss_map.get((a['chain'], a['residue_seq']), 'coil'), 3)
                for a in ca_atoms
            ], dtype=np.int16)
            chain_nums_ca = np.array([
                chain_to_num.get(a['chain'], 0) for a in ca_atoms
            ], dtype=np.int16)
            domain_ids_ca = np.array([
                domain_data.get(f"{a['chain']}_{a['residue_seq']}", 0)
                for a in ca_atoms
            ], dtype=np.int16)
            interface_ca = interface_labels

            vi, vj, vk = vox_ca[:, 0], vox_ca[:, 1], vox_ca[:, 2]
            label_aa[vi, vj, vk] = aa_types_ca
            label_ss[vi, vj, vk] = ss_types_ca
            label_chain[vi, vj, vk] = chain_nums_ca
            label_domain[vi, vj, vk] = domain_ids_ca
            label_interface[vi, vj, vk] = interface_ca

            n_ca_labeled = int((label_aa > 0).sum())
            logger.info(f"   CA-only labels: {n_ca_labeled} voxels "
                        f"(CA atoms={len(ca_atoms)})")
        else:
            n_ca_labeled = 0

        # === 3. backbone_atoms → label_qscore ===
        if backbone_atoms:
            qscore_values_bb = np.array([
                qscore_data.get(f"{a['chain']}_{a['residue_seq']}_{a['atom_name']}", 0.0)
                for a in backbone_atoms
            ], dtype=np.float32)

            vi, vj, vk = vox_bb[:, 0], vox_bb[:, 1], vox_bb[:, 2]
            label_qscore[vi, vj, vk] = qscore_values_bb

            n_qscore = int((label_qscore != 0).sum())
            logger.info(f"   label_qscore: {n_qscore} voxels "
                        f"(backbone atoms={len(backbone_atoms)})")
        else:
            n_qscore = 0

        # === Save 8 label files ===
        # Reopen mrcfile for saving labels (to pass reference header info)
        with mrcfile.open(map_path, mode='r') as ref_mrc:
            label_files = {
                'label_segment.mrc': label_segment,
                'label_atom.mrc': label_atom,
                'label_aa.mrc': label_aa,
                'label_ss.mrc': label_ss,
                'label_qscore.mrc': label_qscore,
                'label_chain.mrc': label_chain,
                'label_domain.mrc': label_domain,
                'label_interface.mrc': label_interface,
            }

            for fname, ldata in label_files.items():
                self._save_label_grid(ldata, ref_mrc, os.path.join(entry_dir, fname))

        # === Statistics ===
        n_interface_voxels = int((label_interface > 0).sum())
        n_domain_voxels = int((label_domain > 0).sum())
        n_unique_domains = len(set(label_domain[label_domain > 0].flatten().tolist())) \
            if n_domain_voxels > 0 else 0

        stats = {
            "n_atoms_total": len(all_atoms),
            "n_atoms_ca": len(ca_atoms),
            "n_atoms_backbone": len(backbone_atoms),
            "n_chains": len(chain_ids),
            "n_voxels_segment": n_segment,
            "n_voxels_ca_labeled": n_ca_labeled,
            "n_voxels_qscore": n_qscore,
            "n_voxels_total": int(data.size),
            "coverage_segment_pct": float(100 * n_segment / data.size),
            "coverage_ca_pct": float(100 * n_ca_labeled / data.size),
            "n_interface_voxels": n_interface_voxels,
            "n_domain_voxels": n_domain_voxels,
            "n_unique_domains": n_unique_domains,
            "chain_map": chain_to_num,
            "label_files": list(label_files.keys()),
            "interface_threshold_A": self.interface_threshold,
            "bio_assembly_expanded": self.bio_assembly_enabled,
            "version": "V3.4",
        }
        with open(os.path.join(entry_dir, "labeling_stats.json"), 'w') as f:
            json.dump(stats, f, indent=2)

        return stats

    def run(self, entry_dirs):
        """Perform voxel labeling for all entries"""
        results = []
        for entry_dir in entry_dirs:
            logger.info(f"  Voxel labeling (V3): {entry_dir}")
            try:
                stats = self.label_voxels(entry_dir)
                if stats:
                    results.append({"entry_dir": entry_dir, "stats": stats})
            except Exception as e:
                logger.error(f"  Labeling failed: {e}", exc_info=True)

        logger.info(f"  Voxel labeling complete: {len(results)} entries")
        return results
