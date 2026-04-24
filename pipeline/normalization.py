"""
Module 3: Normalization - Density map normalization

Percentile normalization: normalize by 95th percentile and clip to [0, 1]
"""
import os
import logging
import numpy as np
import mrcfile # type: ignore

logger = logging.getLogger(__name__)


class Normalizer:
    """Density map percentile normalization"""

    def __init__(self, config):
        self.config = config
        norm_cfg = config.get('normalization', {})
        self.percentile = norm_cfg.get('percentile', 95)

    def normalize_map(self, input_path, output_path):
        """Normalize density map using percentile method."""
        with mrcfile.open(input_path, mode='r') as mrc:
            data = mrc.data[:].astype(np.float32).copy()
            voxel_size = mrc.voxel_size
            origin = mrc.header.origin

        logger.info(f"   Raw range: [{data.min():.4f}, {data.max():.4f}]")

        # Percentile normalization on non-zero values
        nonzero = data[np.nonzero(data)]
        if len(nonzero) > 0:
            p_value = np.percentile(nonzero, self.percentile)
        else:
            p_value = np.percentile(data, self.percentile)
            logger.warning("  No non-zero voxels, using global percentile")

        if p_value <= 0:
            p_value = data.max()
            logger.warning(f"  Percentile <= 0, using max value {p_value:.4f}")

        logger.info(f"   {self.percentile}th percentile: {p_value:.4f}")

        # Normalize and clip
        normalized = data / p_value
        normalized[normalized < 0] = 0
        normalized[normalized > 1] = 1

        logger.info(f"   Normalized range: [{normalized.min():.4f}, {normalized.max():.4f}]")

        # Save with mrcfile
        with mrcfile.new(output_path, overwrite=True) as mrc_out:
            mrc_out.set_data(normalized.astype(np.float32))
            mrc_out.voxel_size = voxel_size
            mrc_out.header.origin = origin

        return output_path

    def run(self, entry_dirs, voxel_size=1.0):
        """Normalize resampled density maps for all entries."""
        results = []
        for entry_dir in entry_dirs:
            input_map = os.path.join(entry_dir, f"map_resample_{voxel_size:.1f}.mrc")
            if not os.path.exists(input_map):
                logger.warning(f"  Skip {entry_dir}: {input_map} not found")
                continue

            output_path = os.path.join(entry_dir, "map_normalized.mrc")
            logger.info(f"  Normalize: {entry_dir}")

            try:
                self.normalize_map(input_map, output_path)
                results.append({"entry_dir": entry_dir, "output": output_path})
            except Exception as e:
                logger.error(f"  Normalize failed: {e}")

        return results
