"""
Module 4: Alignment & Quality Control

- Run phenix.map_model_cc to compute CC metrics
- Parse residue-level CC from cc_per_residue.log
- Compute Q-score (atom-level density fit confidence)
- Support biological assembly expansion

Requires: PHENIX suite installed
"""
import os
import json
import logging
import numpy as np
import gemmi # type: ignore
import mrcfile # type: ignore
import subprocess
import shutil
import re
import tempfile

from pipeline.bio_assembly import expand_to_assembly
from pipeline.qscore import compute_qscore_per_atom, compute_qscore_summary

logger = logging.getLogger(__name__)


def _sanitize_cif_for_phenix(cif_path):
    """
    Sanitize CIF file for PHENIX compatibility.
    
    PHENIX doesn't recognize charged atom types like 'O1-', 'N1+'.
    This function uses gemmi to load structure, reset all atom charges to 0,
    and write a cleaned CIF file.
    
    Returns path to sanitized file (caller must clean up), or None if no changes needed.
    """
    try:
        # Load structure with gemmi
        st = gemmi.read_structure(cif_path)
        st.setup_entities()
        
        has_charges = False
        # Reset all atom charges to 0
        for model in st:
            for chain in model:
                for res in chain:
                    for atom in res:
                        if atom.charge != 0:
                            atom.charge = 0
                            has_charges = True
        
        # If no charges were present, return None to use original
        if not has_charges:
            return None
        
        # Write sanitized structure to temporary file
        fd, temp_path = tempfile.mkstemp(suffix='.cif', prefix='phenix_fixed_')
        os.close(fd)
        
        # Use gemmi's CIF writer
        st.make_mmcif_document().write_file(temp_path)
        logger.info(f"  Sanitized CIF for PHENIX (removed formal charges): {temp_path}")
        return temp_path
        
    except Exception as e:
        logger.debug(f"  CIF sanitization with gemmi failed: {e}")
        return None


def run_phenix_map_model_cc(cif_path, map_path, resolution, entry_dir, use_force=True):
    """Run phenix.map_model_cc command to compute CC metrics"""
    phenix_cmd = "phenix.map_model_cc"
    if shutil.which(phenix_cmd.split('.')[0]) is None:
        logger.warning(f"  {phenix_cmd} not available")
        return None

    # Try to sanitize CIF for PHENIX compatibility (remove charge suffixes from atom types)
    temp_cif_path = None
    cif_to_use = cif_path
    try:
        temp_cif_path = _sanitize_cif_for_phenix(cif_path)
        if temp_cif_path:
            cif_to_use = temp_cif_path
            logger.info(f"   Using sanitized CIF for PHENIX: {os.path.basename(temp_cif_path)}")
    except Exception as e:
        logger.debug(f"  CIF sanitization failed, using original: {e}")

    cmd = [phenix_cmd, cif_to_use, map_path, f"resolution={resolution}"]
    if use_force:
        cmd.append("--force")

    logger.info(f"   Run: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, cwd=entry_dir, capture_output=True, text=True, timeout=600
        )

        # Clean up temp file
        if temp_cif_path and os.path.exists(temp_cif_path):
            try:
                os.remove(temp_cif_path)
            except Exception:
                pass

        if result.returncode != 0:
            logger.warning(f"  phenix.map_model_cc failed: {result.stderr[:500]}")
            return None

        cc_results = parse_cc_from_stdout(result.stdout)
        cc_per_residue = parse_cc_per_residue(os.path.join(entry_dir, "cc_per_residue.log"))

        if cc_results:
            cc_results['cc_per_residue'] = cc_per_residue
            logger.info(f"   Phenix CC: CC_mask={cc_results.get('cc_mask', 0):.4f}, "
                       f"CC_volume={cc_results.get('cc_volume', 0):.4f}")

        # Cleanup unused output
        fsc_log = os.path.join(entry_dir, "map_model_fsc.log")
        if os.path.exists(fsc_log):
            try:
                os.remove(fsc_log)
            except Exception:
                pass

        return cc_results

    except subprocess.TimeoutExpired:
        # Clean up temp file on timeout
        if temp_cif_path and os.path.exists(temp_cif_path):
            try:
                os.remove(temp_cif_path)
            except Exception:
                pass
        logger.warning("  phenix.map_model_cc timeout")
        return None
    except Exception as e:
        # Clean up temp file on error
        if temp_cif_path and os.path.exists(temp_cif_path):
            try:
                os.remove(temp_cif_path)
            except Exception:
                pass
        logger.warning(f"  phenix.map_model_cc error: {e}")
        return None


def parse_cc_from_stdout(stdout_content):
    """Parse CC metrics from phenix.map_model_cc stdout"""
    results = {}

    try:
        for line in stdout_content.split('\n'):
            line = line.strip()
            if line.startswith('CC_mask'):
                parts = line.split(':')
                if len(parts) >= 2:
                    results['cc_mask'] = float(parts[1].strip())
            elif line.startswith('CC_volume'):
                parts = line.split(':')
                if len(parts) >= 2:
                    results['cc_volume'] = float(parts[1].strip())
            elif line.startswith('CC_peaks'):
                parts = line.split(':')
                if len(parts) >= 2:
                    results['cc_peaks'] = float(parts[1].strip())
            elif line.startswith('CC_box'):
                parts = line.split(':')
                if len(parts) >= 2:
                    results['cc_box'] = float(parts[1].strip())

        return results if results else None

    except Exception as e:
        logger.warning(f"  Parse phenix output failed: {e}")
        return None


def parse_cc_per_residue(log_path):
    """Parse residue-level CC from cc_per_residue.log"""
    if not os.path.exists(log_path):
        logger.warning(f"  cc_per_residue.log not found: {log_path}")
        return {}

    residue_cc = {}

    try:
        with open(log_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                # Format: A PRO    5  0.3112   59.246 1.00
                parts = line.split()
                if len(parts) >= 6:
                    chain = parts[0]
                    resname = parts[1]
                    resseq = int(parts[2])
                    cc_val = float(parts[3])
                    b_factor = float(parts[4])
                    occupancy = float(parts[5])

                    key = (chain, resseq, resname)
                    residue_cc[key] = {
                        'cc': cc_val,
                        'b_factor': b_factor,
                        'occupancy': occupancy
                    }

        logger.info(f"   Parsed {len(residue_cc)} residue CC values")
        return residue_cc

    except Exception as e:
        logger.warning(f"  Parse cc_per_residue.log failed: {e}")
        return {}


def _load_mrc_qscore_format(mrc_path: str):
    """
    Load MRC file and convert to qscore format.
    
    Returns grid in [z, y, x] order (matching qscore's convention),
    with global_origin as [x, y, z] in Angstroms.
    
    This follows qscore's mrc_utils.load_mrc() logic.
    """
    with mrcfile.open(mrc_path, mode='r') as mrc:
        # Get axis arrangement from header
        c = mrc.header["mapc"]
        r = mrc.header["mapr"]
        s = mrc.header["maps"]
        
        # Calculate global origin (matching qscore's logic)
        origin = mrc.header.origin
        global_origin = np.array([origin.x, origin.y, origin.z], dtype=np.float64)
        global_origin[0] += mrc.header["nxstart"]
        global_origin[1] += mrc.header["nystart"]
        global_origin[2] += mrc.header["nzstart"]
        global_origin *= float(mrc.voxel_size.x)
        
        # Load data and reorder to [z, y, x] (qscore's convention)
        # mrc.data is ordered according to mapc/mapr/maps
        data = mrc.data[:]
        
        if c == 1 and r == 2 and s == 3:
            # Fast=X, Medium=Y, Slow=Z -> data is [Z, Y, X], already [z, y, x]
            grid = data
        elif c == 3 and r == 2 and s == 1:
            # Fast=Z, Medium=Y, Slow=X -> data is [X, Y, Z], need [z, y, x]
            grid = np.moveaxis(data, [0, 1, 2], [2, 1, 0])
        elif c == 2 and r == 1 and s == 3:
            # Fast=Y, Medium=X, Slow=Z -> data is [Z, X, Y], need [z, y, x]
            grid = np.moveaxis(data, [1, 2, 0], [2, 1, 0])
        else:
            raise RuntimeError(f"MRC file axis arrangement not supported: mapc={c}, mapr={r}, maps={s}")
        
        voxel_size = float(mrc.voxel_size.x)
        
    return grid, voxel_size, global_origin


class AlignmentQC:
    """Alignment validation and quality control using PHENIX"""

    def __init__(self, config):
        self.config = config
        qc_cfg = config['alignment_qc']
        self.default_resolution = qc_cfg.get('default_resolution', 2.0)
        bio_cfg = config.get('bio_assembly', {})
        self.bio_assembly_enabled = bio_cfg.get('enabled', True)
        self.assembly_id = bio_cfg.get('assembly_id', '1')
        self.max_chains = bio_cfg.get('max_chains', 200)

    def load_structure(self, cif_path):
        """Load mmCIF/PDB structure"""
        st = gemmi.read_structure(cif_path)
        st.setup_entities()
        return st

    def _get_resolution(self, entry_dir):
        """Read resolution from metadata.json or use default"""
        meta_path = os.path.join(entry_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            res = meta.get("resolution")
            if res is not None:
                return float(res)
        logger.info(f"   No resolution info, use default {self.default_resolution}A")
        return self.default_resolution

    def get_atom_coords(self, structure):
        """Extract all atom coordinates from structure"""
        atoms = []
        model = structure[0]
        for chain in model:
            for residue in chain:
                if residue.name == "HOH":
                    continue
                for atom in residue:
                    atoms.append({
                        'pos': atom.pos,
                        'coord': np.array([atom.pos.x, atom.pos.y, atom.pos.z]),
                        'name': atom.name,
                        'element': atom.element.name,
                        'residue_name': residue.name,
                        'residue_seq': residue.seqid.num,
                        'chain': chain.name,
                        'b_factor': atom.b_iso,
                    })
        return atoms

    def evaluate_entry(self, entry_dir):
        """Evaluate alignment quality for one entry using phenix"""
        map_path = os.path.join(entry_dir, "raw_map.map")
        if not os.path.exists(map_path):
            map_path = os.path.join(entry_dir, "map_normalized.mrc")
        model_path = os.path.join(entry_dir, "model.cif")

        if not os.path.exists(map_path) or not os.path.exists(model_path):
            logger.warning(f"Skip {entry_dir}: missing files")
            return None

        # Load map in qscore format: grid in [z, y, x] order
        grid, voxel_size, global_origin = _load_mrc_qscore_format(map_path)
        nz, ny, nx = grid.shape
        logger.info(f"   Grid: ({nx},{ny},{nz}), voxel: {voxel_size:.3f}Å, "
                   f"origin: ({global_origin[0]:.2f},{global_origin[1]:.2f},{global_origin[2]:.2f})")
        
        logger.info(f"   Use raw map for CC: {map_path}")

        # Load structure and expand to bio-assembly
        structure = self.load_structure(model_path)
        n_orig_atoms = sum(
            1 for ch in structure[0] for res in ch
            if res.name != "HOH" for _ in res
        )

        if self.bio_assembly_enabled:
            structure = expand_to_assembly(
                structure,
                assembly_id=self.assembly_id,
                max_chains=self.max_chains
            )

        atoms = self.get_atom_coords(structure)
        logger.info(f"   Atoms: {n_orig_atoms} -> {len(atoms)} (expanded)")

        resolution = self._get_resolution(entry_dir)

        # Run phenix for CC metrics
        phenix_cc = run_phenix_map_model_cc(
            model_path, map_path, resolution, entry_dir, use_force=True
        )

        if phenix_cc is None:
            logger.error(f"  phenix.map_model_cc failed, skip {entry_dir}")
            return None

        cc_results = {
            'cc_box': phenix_cc.get('cc_box', 0.0),
            'cc_mask': phenix_cc.get('cc_mask', 0.0),
            'cc_volume': phenix_cc.get('cc_volume', 0.0),
            'cc_peaks': phenix_cc.get('cc_peaks', 0.0),
        }
        cc_per_residue = phenix_cc.get('cc_per_residue', {})

        if cc_per_residue:
            cc_residue_dict = {}
            for (chain, resseq, resname), data_dict in cc_per_residue.items():
                key = f"{chain}_{resseq}_{resname}"
                cc_residue_dict[key] = data_dict
            cc_residue_path = os.path.join(entry_dir, "cc_per_residue.json")
            with open(cc_residue_path, 'w') as f:
                json.dump(cc_residue_dict, f, indent=2)
            logger.info(f"   Residue CC saved: {cc_residue_path} ({len(cc_residue_dict)} residues)")

        logger.info(f"   Phenix CC: CC_box={cc_results['cc_box']:.4f}, "
                    f"CC_mask={cc_results['cc_mask']:.4f}, "
                    f"CC_volume={cc_results['cc_volume']:.4f}, "
                    f"CC_peaks={cc_results['cc_peaks']:.4f}")

        # Build metrics dict
        metrics = {
            "cc_box": cc_results['cc_box'],
            "cc_mask": cc_results['cc_mask'],
            "cc_volume": cc_results['cc_volume'],
            "cc_peaks": cc_results['cc_peaks'],
            "cc_source": "phenix",
            "cc_per_residue_file": "cc_per_residue.json",
            "resolution": resolution,
            "n_atoms_orig": n_orig_atoms,
            "n_atoms_expanded": len(atoms),
            "n_chains": len(set(a['chain'] for a in atoms)),
            "bio_assembly_expanded": self.bio_assembly_enabled,
            "grid_shape": [int(nx), int(ny), int(nz)],
            "spacing": [float(voxel_size), float(voxel_size), float(voxel_size)],
        }

        # Compute Q-score using the bio-assembly expanded structure
        try:
            qscore_cfg = self.config.get('qscore', {})
            qscores, residue_qscores = compute_qscore_per_atom(
                grid, global_origin, voxel_size, structure,
                ref_gaussian_width=qscore_cfg.get('ref_gaussian_width', 0.6),
                num_points=qscore_cfg.get('num_points', 8),
            )
            qscore_summary = compute_qscore_summary(qscores)
            metrics.update(qscore_summary)
            logger.info(f"   Q-score: mean={qscore_summary['q_score_mean']:.3f}, "
                        f"median={qscore_summary['q_score_median']:.3f}")

            # Save per-atom Q-scores
            qscore_dict = {}
            for (chain, resseq, atomname), val in qscores.items():
                key = f"{chain}_{resseq}_{atomname}"
                qscore_dict[key] = round(val, 6)
            qscore_path = os.path.join(entry_dir, "qscores.json")
            with open(qscore_path, 'w') as f:
                json.dump(qscore_dict, f)
            logger.info(f"   Q-score per-atom saved: {qscore_path} ({len(qscore_dict)} atoms)")

            # Save per-residue Q-scores
            qscore_residue_dict = {}
            for (chain, resseq), val in residue_qscores.items():
                key = f"{chain}_{resseq}"
                qscore_residue_dict[key] = round(val, 6)
            qscore_residue_path = os.path.join(entry_dir, "qscores_residue.json")
            with open(qscore_residue_path, 'w') as f:
                json.dump(qscore_residue_dict, f)
            logger.info(f"   Q-score per-residue saved: {qscore_residue_path} ({len(qscore_residue_dict)} residues)")

        except Exception as e:
            logger.warning(f"  Q-score compute failed: {e}", exc_info=True)

        qc_path = os.path.join(entry_dir, "qc_metrics.json")
        with open(qc_path, 'w') as f:
            json.dump(metrics, f, indent=2)

        return metrics

    def run(self, entry_dirs):
        """Run alignment validation and QC for all entries"""
        results = []

        for entry_dir in entry_dirs:
            logger.info(f"   QC: {entry_dir}")
            try:
                metrics = self.evaluate_entry(entry_dir)
                if metrics is not None:
                    results.append({"entry_dir": entry_dir, "metrics": metrics})
            except Exception as e:
                logger.error(f"  QC failed: {e}", exc_info=True)

        logger.info(f"  QC done: {len(results)} entries")
        return results
