"""
Bio Assembly - Biological assembly expansion

Functions:
- Expand asymmetric unit to complete biological assembly
- Example: apoferritin (24-mer) expands from ~3000 atoms to ~76000 atoms
- Fallback handling when no assembly information exists (returns original structure)
- Safety limits to prevent memory overflow
"""
import logging
import gemmi # type: ignore

logger = logging.getLogger(__name__)


def expand_to_assembly(structure, assembly_id="1", max_chains=200):
    """
    Expand structure to complete biological assembly

    Args:
        structure: gemmi.Structure object
        assembly_id: Assembly ID (default "1", the first assembly)
        max_chains: Maximum chain limit to prevent memory overflow

    Returns:
        Expanded gemmi.Structure (or clone of original if no assembly info)
    """
    # Check if assembly information exists
    if not structure.assemblies:
        logger.info("  No assembly information, using original structure")
        return structure.clone()

    # Find specified assembly
    assembly = None
    for asm in structure.assemblies:
        if asm.name == assembly_id:
            assembly = asm
            break

    if assembly is None:
        # Fallback to first assembly
        assembly = structure.assemblies[0]
        logger.info(f"   Assembly '{assembly_id}' not found, using first: '{assembly.name}'")

    # Estimate chains after expansion
    n_orig_chains = len(structure[0])
    n_ops = sum(len(gen.operators) for gen in assembly.generators)
    estimated_chains = n_ops * n_orig_chains if n_ops > 0 else n_orig_chains
    logger.info(f"   Assembly '{assembly.name}': {n_ops} symmetry ops, "
                f"estimated {estimated_chains} chains")

    if estimated_chains > max_chains:
        logger.warning(f"  Estimated chains ({estimated_chains}) exceeds limit ({max_chains}), "
                       f"using original structure")
        return structure.clone()

    # Perform expansion
    try:
        model = structure[0]
        new_st = structure.clone()
        new_model = gemmi.make_assembly(
            assembly, model, gemmi.HowToNameCopiedChain.Short
        )
        new_st[0] = new_model

        # Statistics
        n_new_chains = len(new_st[0])
        n_new_atoms = sum(
            1 for chain in new_st[0]
            for res in chain if res.name != "HOH"
            for _ in res
        )
        logger.info(f"   Expansion complete: {n_orig_chains} -> {n_new_chains} chains, "
                     f"{n_new_atoms} atoms")
        return new_st
    except Exception as e:
        logger.error(f"  Assembly expansion failed: {e}")
        return structure.clone()


def get_assembly_info(structure):
    """
    Get assembly information summary

    Returns:
        dict: Assembly information
    """
    info = {
        "n_assemblies": len(structure.assemblies),
        "assemblies": [],
    }
    for asm in structure.assemblies:
        n_ops = sum(len(gen.operators) for gen in asm.generators)
        info["assemblies"].append({
            "name": asm.name,
            "n_operators": n_ops,
        })
    return info
