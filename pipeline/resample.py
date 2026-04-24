"""
Module 2: Resample - Density map resampling

Resample density maps to uniform voxel size using scipy.ndimage.zoom.
Uses mrcfile for MRC coordinate handling.

Handles non-standard MRC axis arrangements (mapc/mapr/maps) by first
reordering data to standard [z, y, x] format before resampling.
"""
import os
import logging
import numpy as np
import mrcfile # type: ignore
from scipy.ndimage import zoom

logger = logging.getLogger(__name__)


class Resampler:
    """Resample density maps to uniform voxel size"""

    def __init__(self, config):
        self.config = config
        self.target_voxel_sizes = config['resample']['target_voxel_sizes']
        self.interp_order = config['resample']['interpolation_order']

    def _load_mrc_standard_order(self, mrc_path):
        """
        Load MRC file and reorder data to standard [z, y, x] order.
        
        Returns:
            grid: numpy array in [z, y, x] order
            voxel_size: (vx, vy, vz) tuple in Angstroms
            origin: MRC origin from header
            cella, cellb: cell dimensions and angles
        """
        with mrcfile.open(mrc_path, mode='r') as mrc:
            c = mrc.header["mapc"]
            r = mrc.header["mapr"]
            s = mrc.header["maps"]
            
            data = mrc.data[:].astype(np.float32).copy()
            origin = mrc.header.origin
            cella = mrc.header.cella
            cellb = mrc.header.cellb
            
            # Get voxel sizes for each axis
            # Note: mrc.voxel_size returns size according to storage order
            vs = mrc.voxel_size
            voxel_size_storage = (vs['x'], vs['y'], vs['z'])
            
            # Reorder data to [z, y, x] standard order
            # and get corresponding voxel sizes in [z, y, x] order
            if c == 1 and r == 2 and s == 3:
                # Fast=X, Medium=Y, Slow=Z -> data is [Z, Y, X]
                # Already in [z, y, x] order
                grid = data
                voxel_size = voxel_size_storage  # (vx, vy, vz)
            elif c == 3 and r == 2 and s == 1:
                # Fast=Z, Medium=Y, Slow=X -> data is [X, Y, Z]
                # Need to reorder to [z, y, x]
                grid = np.moveaxis(data, [0, 1, 2], [2, 1, 0])
                # Original: [X, Y, Z] with voxel (vz, vy, vx)
                # After moveaxis: [Z, Y, X] with voxel (vx, vy, vz)
                voxel_size = (voxel_size_storage[2], voxel_size_storage[1], voxel_size_storage[0])
            elif c == 2 and r == 1 and s == 3:
                # Fast=Y, Medium=X, Slow=Z -> data is [Z, X, Y]
                # Need to reorder to [z, y, x]
                grid = np.moveaxis(data, [0, 2, 1], [0, 2, 1])
                # Original: [Z, X, Y] with voxel (vy, vx, vz)
                # After moveaxis: [Z, Y, X] with voxel (vx, vy, vz)
                voxel_size = (voxel_size_storage[1], voxel_size_storage[0], voxel_size_storage[2])
            else:
                raise RuntimeError(
                    f"MRC file axis arrangement not supported: mapc={c}, mapr={r}, maps={s}"
                )
            
        return grid, voxel_size, origin, cella, cellb

    def resample_map(self, input_path, output_path, target_voxel_size):
        """Resample MRC map to target voxel size"""
        # Load and reorder to standard [z, y, x] order
        grid, voxel_size, origin, cella, cellb = self._load_mrc_standard_order(input_path)
        
        # voxel_size is now (vx, vy, vz) corresponding to axes (x, y, z)
        logger.info(f"   Original voxel: ({voxel_size[0]:.3f}, {voxel_size[1]:.3f}, {voxel_size[2]:.3f})")
        logger.info(f"   Grid (z, y, x): {grid.shape}")
        logger.info(f"   Target voxel: {target_voxel_size}A")

        # Calculate zoom factors for each axis
        # grid.shape is (nz, ny, nx), voxel_size is (vx, vy, vz)
        zoom_factors = np.array([
            voxel_size[2] / target_voxel_size,  # z axis: shape[0], voxel[2]
            voxel_size[1] / target_voxel_size,  # y axis: shape[1], voxel[1]
            voxel_size[0] / target_voxel_size,  # x axis: shape[2], voxel[0]
        ])

        if np.allclose(zoom_factors, 1.0, atol=0.01):
            logger.info("  Voxel size already target, copy directly")
            resampled = grid.copy()
        else:
            logger.info(f"   Zoom factors (z, y, x): {zoom_factors}")
            resampled = zoom(grid, zoom_factors, order=self.interp_order)

        logger.info(f"   Resampled shape (z, y, x): {resampled.shape}")

        # Save with mrcfile - data is already in [z, y, x] order (standard)
        with mrcfile.new(output_path, overwrite=True) as mrc_out:
            mrc_out.set_data(resampled.astype(np.float32))
            # Update voxel size to target (isotropic)
            mrc_out.voxel_size = (target_voxel_size, target_voxel_size, target_voxel_size)
            # Keep original origin
            mrc_out.header.origin = origin
            mrc_out.header.cella = cella
            mrc_out.header.cellb = cellb
            # Ensure axis arrangement is standard (1, 2, 3)
            mrc_out.header.mapc = 1
            mrc_out.header.mapr = 2
            mrc_out.header.maps = 3

        logger.info(f"   Resample done: {output_path}")
        return output_path

    def run(self, entry_dirs):
        """Resample density maps for all entries"""
        results = []
        for entry_dir in entry_dirs:
            raw_map = os.path.join(entry_dir, "raw_map.map")
            if not os.path.exists(raw_map):
                logger.warning(f"Skip {entry_dir}: raw_map.map not found")
                continue

            logger.info(f"  Process: {entry_dir}")
            for vs in self.target_voxel_sizes:
                output_path = os.path.join(entry_dir, f"map_resample_{vs:.1f}.mrc")
                try:
                    self.resample_map(raw_map, output_path, vs)
                    results.append({
                        "entry_dir": entry_dir,
                        "voxel_size": vs,
                        "output": output_path
                    })
                except Exception as e:
                    logger.error(f"  Resample failed ({vs}A): {e}", exc_info=True)

        return results
