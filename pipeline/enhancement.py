"""
Module 6: Enhancement Labeling

Functions:
- Generate simulated density map (low noise) from atomic model as denoising training labels
- Generate per ChimeraX molmap spec, consistent with alignment_qc sim_map parameters
- Support bio assembly expansion
- Reference: https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/molmap.html
"""
import os
import json
import logging
import tempfile
import numpy as np
import gemmi # type: ignore
import mrcfile # type: ignore

from pipeline.bio_assembly import expand_to_assembly

logger = logging.getLogger(__name__)


class EnhancementLabeler:
    """Generate simulated density map from atomic model"""

    def __init__(self, config):
        self.config = config
        enh_cfg = config['enhancement']
        self.resolution = enh_cfg.get('sim_resolution', 2.0)
        # Bio assembly config
        bio_cfg = config.get('bio_assembly', {})
        self.bio_assembly_enabled = bio_cfg.get('enabled', True)
        self.assembly_id = bio_cfg.get('assembly_id', '1')
        self.max_chains = bio_cfg.get('max_chains', 200)

    def _get_resolution(self, entry_dir):
        """Read resolution from metadata.json"""
        meta_path = os.path.join(entry_dir, "metadata.json")
        if os.path.exists(meta_path):
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            res = meta.get("resolution")
            if res is not None:
                return float(res)
        return self.resolution

    def generate_mol_map(self, entry_dir):
        """
        Generate simulated density map mol_map.mrc using ChimeraX molmap command

        Use onGrid parameter to ensure output matches reference map dimensions.
        Use symmetry biomt for biomolecular assemblies.
        Reference: https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/molmap.html
        """
        map_path = os.path.join(entry_dir, "map_normalized.mrc")
        model_path = os.path.join(entry_dir, "model.cif")

        if not os.path.exists(map_path) or not os.path.exists(model_path):
            logger.warning(f"  Skip {entry_dir}: missing files")
            return None
        
        # Read reference map info with mrcfile (just to verify it exists and get metadata)
        with mrcfile.open(map_path, mode='r') as mrc:
            data_shape = mrc.data.shape
            voxel_size = mrc.voxel_size
            origin = mrc.header.origin
            logger.info(f"   Reference map: shape={data_shape}, voxel=({voxel_size['x']:.2f},{voxel_size['y']:.2f},{voxel_size['z']:.2f})")

        # Load structure
        st = gemmi.read_structure(model_path)
        st.setup_entities()

        # Bio assembly expansion
        if self.bio_assembly_enabled:
            st = expand_to_assembly(
                st,
                assembly_id=self.assembly_id,
                max_chains=self.max_chains
            )

        # Get resolution
        resolution = self._get_resolution(entry_dir)

        # Save as PDB format (ChimeraX molmap requires PDB)
        with tempfile.TemporaryDirectory() as tmpdir:
            pdb_path = os.path.join(tmpdir, "model.pdb")
            st.write_pdb(pdb_path)
            
            # Generate molmap using ChimeraX
            output_path = os.path.join(entry_dir, "mol_map.mrc")
            
            from pipeline.molmap import generate_molmap
            success = generate_molmap(
                pdb_path=pdb_path,
                reference_map_path=map_path,
                resolution=resolution,
                output_path=output_path,
                use_symmetry=self.bio_assembly_enabled
            )
            
            if success:
                # Normalize generated molmap
                from pipeline.normalization import Normalizer
                normalizer = Normalizer(self.config)
                normalized_path = os.path.join(entry_dir, "mol_map_normalized.mrc")
                normalizer.normalize_map(output_path, normalized_path)
                logger.info(f"   Simulated density map saved: {output_path}")
                logger.info(f"   Normalized molmap saved: {normalized_path}")
                return normalized_path  # Return normalized path
            else:
                logger.error(f"  mol_map generation failed")
                return None

    def run(self, entry_dirs):
        """Generate simulated density maps for all entries"""
        results = []
        for entry_dir in entry_dirs:
            logger.info(f"  Enhancement labeling: {entry_dir}")
            try:
                output = self.generate_mol_map(entry_dir)
                if output:
                    results.append({"entry_dir": entry_dir, "output": output})
            except Exception as e:
                logger.error(f"  Enhancement labeling failed: {e}", exc_info=True)

        logger.info(f"  Enhancement labeling complete: {len(results)} entries")
        return results
