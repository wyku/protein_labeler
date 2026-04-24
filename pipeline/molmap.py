"""
Module: Molmap - Generate simulated density map using ChimeraX

Generate simulated density map using ChimeraX molmap command:
- Input: PDB format model (supports symmetry biomt for bio assemblies)
- Reference grid: use onGrid parameter to specify reference map to ensure consistent output dimensions
- Output: simulated density map with same dimensions as reference map

Reference: https://www.rbvi.ucsf.edu/chimerax/docs/user/commands/molmap.html
"""
import os
import logging
import subprocess
import shutil

logger = logging.getLogger(__name__)


def generate_molmap(pdb_path, reference_map_path, resolution, output_path,
                    use_symmetry=True, timeout=300):
    """
    Generate simulated density map using ChimeraX molmap command

    Args:
        pdb_path: PDB format model file path
        reference_map_path: Reference map file path (for onGrid parameter)
        resolution: Resolution (Å)
        output_path: Output molmap file path
        use_symmetry: Whether to use symmetry biomt option for bio assemblies
        timeout: Command timeout (seconds)

    Returns:
        bool: True if success, False if failed
    """
    # Check if ChimeraX is available
    chimerax_cmd = shutil.which("chimerax")
    if chimerax_cmd is None:
        logger.warning("  ChimeraX not found, trying chimera...")
        chimerax_cmd = shutil.which("chimera")
        if chimerax_cmd is None:
            logger.error("  Both ChimeraX and Chimera unavailable, cannot generate molmap")
            return False

    # Ensure input files exist
    if not os.path.exists(pdb_path):
        logger.error(f"  PDB file not found: {pdb_path}")
        return False
    if not os.path.exists(reference_map_path):
        logger.error(f"  Reference map file not found: {reference_map_path}")
        return False

    # Build ChimeraX command
    # Model IDs: #1 = PDB, #2 = reference map, #3 = molmap generated density
    
    # Escape special characters in paths
    pdb_path_escaped = pdb_path.replace('"', '\\"')
    ref_map_path_escaped = reference_map_path.replace('"', '\\"')
    output_path_escaped = output_path.replace('"', '\\"')

    # Build molmap command part - onGrid uses #2 (reference map)
    if use_symmetry:
        # Use symmetry biomt for bio assemblies
        molmap_cmd = f"molmap #1 {resolution:.2f} symmetry biomt onGrid #2"
    else:
        # No symmetry
        molmap_cmd = f"molmap #1 {resolution:.2f} onGrid #2"

    # Full command chain: open PDB (#1), open reference map (#2), then molmap to generate #3
    cmd_str = (
        f'open "{pdb_path_escaped}"; '
        f'open "{ref_map_path_escaped}"; '
        f'{molmap_cmd}; '
        f'save "{output_path_escaped}" models #3; '
        f'exit'
    )

    cmd = [chimerax_cmd, "--nogui", "--exit", "--cmd", cmd_str]

    logger.info(f"   Running ChimeraX molmap (res={resolution:.2f}Å, symmetry={use_symmetry})")
    logger.debug(f"  Command: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout
        )

        if result.returncode != 0:
            logger.warning(f"  ChimeraX failed (code={result.returncode}):")
            if result.stderr:
                logger.warning(f"  stderr: {result.stderr[:1000]}")
            if result.stdout:
                logger.debug(f"  stdout: {result.stdout[:1000]}")
            return False

        # Check if output file was generated
        if not os.path.exists(output_path):
            logger.error(f"  Output file not generated: {output_path}")
            return False

        logger.info(f"   Molmap generation successful: {output_path}")
        return True

    except subprocess.TimeoutExpired:
        logger.error(f"  ChimeraX timeout (> {timeout}s)")
        return False
    except Exception as e:
        logger.error(f"  ChimeraX error: {e}")
        return False
