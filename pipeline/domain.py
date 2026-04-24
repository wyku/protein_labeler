"""
Module 5a: Domain Segmentation

Functionality:
- Wrap the Merizo deep learning tool for protein domain segmentation
- Convert mmCIF to PDB (Merizo requires PDB input)
- Run Merizo separately for each protein chain in the ASU
- Propagate domain assignments to expanded symmetry-related chains by residue number, with incremented IDs
- Fallback strategy: return an empty mapping when Merizo is unavailable
"""
import os
import json
import logging
import shutil
import subprocess
import tempfile
import gemmi # type: ignore

logger = logging.getLogger(__name__)


class DomainSegmenter:
    """Wrapper for Merizo domain segmentation"""

    def __init__(self, config):
        self.config = config
        dom_cfg = config.get('domain_segmentation', {})
        self.enabled = dom_cfg.get('enabled', True)
        self.merizo_path = dom_cfg.get('merizo_path', 'tools/merizo')
        self.device = dom_cfg.get('device', 'cpu')

    def _check_merizo(self):
        """Check whether Merizo is available"""
        predict_script = os.path.abspath(os.path.join(self.merizo_path, 'predict.py'))
        if not os.path.exists(predict_script):
            logger.warning(f"  Merizo unavailable: {predict_script} does not exist")
            return False
        try:
            import torch
            return True
        except ImportError:
            logger.warning("  Merizo unavailable: PyTorch is not installed")
            return False

    def _cif_to_pdb(self, cif_path, pdb_path):
        """Convert mmCIF to PDB format using gemmi (Merizo requires PDB input)"""
        st = gemmi.read_structure(cif_path)
        st.setup_entities()
        st.write_pdb(pdb_path)
        logger.info(f"   mmCIF → PDB conversion completed: {pdb_path}")

    def _run_merizo(self, pdb_path, output_dir, pdb_chain='A'):
        """
        Run Merizo domain segmentation

        Returns:
            Path to the Merizo output directory ({pdb_without_ext}_merizo_v2),
            or None on failure
        """
        predict_script = os.path.abspath(os.path.join(self.merizo_path, 'predict.py'))
        merizo_dir = os.path.abspath(self.merizo_path)

        cmd = [
            'python', predict_script,
            '-d', self.device,
            '-i', pdb_path,
            '--save_domains',
            '--return_indices',
            '--pdb_chain', pdb_chain,
        ]

        logger.info(f"   Running Merizo (chain {pdb_chain}): {' '.join(cmd)}")
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=600,
                cwd=merizo_dir,
            )
            if proc.returncode != 0:
                logger.warning(f"  Merizo failed (returncode={proc.returncode})")
                if proc.stderr:
                    logger.warning(f"  stderr: {proc.stderr[:500]}")
                return None

            pdb_bn = os.path.splitext(pdb_path)[0]
            merizo_out = pdb_bn + "_merizo_v2"

            stdout_text = proc.stdout.strip() if proc.stdout else ""
            logger.info(f"   Merizo stdout: {stdout_text[:200]}")

            return merizo_out

        except subprocess.TimeoutExpired:
            logger.warning("  Merizo timed out (>600s)")
            return None
        except Exception as e:
            logger.warning(f"  Merizo raised an exception: {e}")
            return None

    def _parse_merizo_output(self, output_dir, pdb_name, target_chain="A"):
        """
        Parse Merizo output files

        Prefer parsing the .idx file (format: residue_num:domain_id,...)
        Fall back to domain PDB files

        Returns:
            domain_map: {(chain, resseq): domain_id} mapping
            n_domains: total number of domains
            domain_boundaries: domain boundary information
        """
        domain_map = {}
        domain_boundaries = {}

        # Method 1: parse the .idx file (most reliable)
        idx_path = output_dir + ".idx"
        if os.path.exists(idx_path):
            try:
                with open(idx_path) as f:
                    content = f.read().strip()
                if content:
                    dom_ranges = {}
                    for pair in content.split(','):
                        pair = pair.strip()
                        if ':' not in pair:
                            continue
                        resnum_str, domid_str = pair.split(':')
                        resseq = int(float(resnum_str))
                        domid = int(float(domid_str))
                        if domid == 0:
                            continue
                        domain_map[(target_chain, resseq)] = domid
                        if domid not in dom_ranges:
                            dom_ranges[domid] = []
                        dom_ranges[domid].append(resseq)

                    for dom_id, residues in dom_ranges.items():
                        domain_boundaries[str(dom_id)] = {
                            "chain": target_chain,
                            "start": min(residues),
                            "end": max(residues),
                            "n_residues": len(residues),
                        }
                    n_domains = len(set(domain_map.values())) if domain_map else 0
                    logger.info(f"   Parsed Merizo .idx (chain {target_chain}): "
                                f"{n_domains} domains, {len(domain_map)} residues")
                    return domain_map, n_domains, domain_boundaries
            except Exception as e:
                logger.warning(f"  Failed to parse .idx file: {e}")

        # Method 2: parse domain PDB files
        import glob as globmod
        if os.path.isdir(output_dir):
            domain_pdbs = sorted(globmod.glob(os.path.join(output_dir, f"*domain*.pdb")))
            if not domain_pdbs:
                domain_pdbs = sorted(globmod.glob(os.path.join(output_dir, "*.pdb")))
                domain_pdbs = [p for p in domain_pdbs if pdb_name not in os.path.basename(p)]

            if domain_pdbs:
                for dom_idx, pdb_file in enumerate(domain_pdbs, start=1):
                    try:
                        st = gemmi.read_structure(pdb_file)
                        model = st[0]
                        res_start = None
                        res_end = None
                        for chain in model:
                            for residue in chain:
                                resseq = residue.seqid.num
                                domain_map[(target_chain, resseq)] = dom_idx
                                if res_start is None or resseq < res_start:
                                    res_start = resseq
                                if res_end is None or resseq > res_end:
                                    res_end = resseq

                        if res_start is not None:
                            domain_boundaries[str(dom_idx)] = {
                                "chain": target_chain,
                                "start": res_start,
                                "end": res_end,
                            }
                    except Exception as e:
                        logger.warning(f"  Failed to parse domain PDB {pdb_file}: {e}")

        # Method 3: parse text output (chopping format)
        if not domain_map:
            import glob as globmod
            txt_files = globmod.glob(os.path.join(output_dir, "*.txt")) \
                if os.path.isdir(output_dir) else []
            for txt_file in txt_files:
                try:
                    domain_map, domain_boundaries = self._parse_chopping_file(txt_file)
                    if domain_map:
                        break
                except Exception:
                    continue

        n_domains = len(set(domain_map.values())) if domain_map else 0
        logger.info(f"   Merizo result (chain {target_chain}): "
                    f"{n_domains} domains, {len(domain_map)} residues")
        return domain_map, n_domains, domain_boundaries

    def _parse_chopping_file(self, txt_path):
        """Parse a Merizo chopping-format text file"""
        domain_map = {}
        domain_boundaries = {}

        with open(txt_path) as f:
            content = f.read().strip()

        if not content:
            return domain_map, domain_boundaries

        for line in content.split('\n'):
            line = line.strip()
            if not line or line.startswith('#'):
                continue

            segments = line.split(',')
            for dom_idx, seg in enumerate(segments, start=1):
                seg = seg.strip()
                if ':' in seg:
                    chain_part, range_part = seg.split(':', 1)
                else:
                    chain_part = 'A'
                    range_part = seg

                if '-' in range_part:
                    try:
                        start, end = range_part.split('-')
                        start, end = int(start), int(end)
                        for resseq in range(start, end + 1):
                            domain_map[(chain_part, resseq)] = dom_idx
                        domain_boundaries[str(dom_idx)] = {
                            "chain": chain_part,
                            "start": start,
                            "end": end,
                        }
                    except ValueError:
                        continue

        return domain_map, domain_boundaries

    def _expand_domains_to_assembly(self, model_path, asu_domain_map, n_asu_domains):
        """
        Expand ASU domain assignments to the full assembly

        Domain IDs are incremented for each ASU copy:
        if the ASU has N domains, then copy 0 keeps 1..N,
        copy 1 becomes N+1..2N, and so on

        Returns:
            expanded_map: {(chain, resseq): dom_id} expanded mapping
            total_domains: total number of domains
        """
        from pipeline.bio_assembly import expand_to_assembly

        bio_cfg = self.config.get('bio_assembly', {})
        if not bio_cfg.get('enabled', True):
            return asu_domain_map, n_asu_domains

        st = gemmi.read_structure(model_path)
        st.setup_entities()

        # Protein residue numbers for each ASU chain
        orig_chain_resseqs = {}
        for chain in st[0]:
            resseqs = set()
            for res in chain:
                info = gemmi.find_tabulated_residue(res.name)
                if info.kind == gemmi.ResidueKind.AA:
                    resseqs.add(res.seqid.num)
            if resseqs:
                orig_chain_resseqs[chain.name] = resseqs

        # Group ASU domains by original chain: {chain_name: {resseq: dom_id}}
        asu_by_chain = {}
        for (chain, resseq), dom_id in asu_domain_map.items():
            if chain not in asu_by_chain:
                asu_by_chain[chain] = {}
            asu_by_chain[chain][resseq] = dom_id

        # Expand assembly
        expanded_st = expand_to_assembly(
            st,
            assembly_id=bio_cfg.get('assembly_id', '1'),
            max_chains=bio_cfg.get('max_chains', 200),
        )

        # Match each expanded chain to its original chain and propagate domain IDs
        expanded_map = {}
        copy_counter = {}

        for chain in expanded_st[0]:
            exp_resseqs = set()
            for res in chain:
                info = gemmi.find_tabulated_residue(res.name)
                if info.kind == gemmi.ResidueKind.AA:
                    exp_resseqs.add(res.seqid.num)

            if not exp_resseqs:
                continue

            # Find the original chain with the highest overlap
            best_match = None
            best_overlap = 0
            for orig_name, orig_resseqs in orig_chain_resseqs.items():
                overlap = len(exp_resseqs & orig_resseqs)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = orig_name

            if best_match is None or best_match not in asu_by_chain:
                continue

            # Copy index
            if best_match not in copy_counter:
                copy_counter[best_match] = 0
            copy_idx = copy_counter[best_match]
            copy_counter[best_match] += 1

            # Propagate domain IDs with offset = copy_idx * n_asu_domains
            offset = copy_idx * n_asu_domains
            for resseq, dom_id in asu_by_chain[best_match].items():
                expanded_map[(chain.name, resseq)] = dom_id + offset

        total_domains = max(expanded_map.values()) if expanded_map else 0
        n_copies = max(copy_counter.values()) if copy_counter else 0
        logger.info(f"   Domain expansion: ASU {n_asu_domains} domains × "
                    f"{n_copies} copies → {total_domains} total domains")

        return expanded_map, total_domains

    def segment_entry(self, entry_dir):
        """
        Perform domain segmentation for a single entry

        Strategy:
        1. Run Merizo separately on each protein chain in the ASU
        2. Merge results with globally unique domain IDs
        3. Propagate by residue number to symmetry-expanded chains, with incremented IDs per copy
        """
        model_path = os.path.join(entry_dir, "model.cif")
        output_path = os.path.join(entry_dir, "domain_assignment.json")

        empty_result = {
            "n_domains": 0,
            "n_asu_domains": 0,
            "domains": {},
            "domain_boundaries": {},
            "method": "none",
        }

        if not self.enabled:
            logger.info(f"   Domain segmentation is disabled")
            with open(output_path, 'w') as f:
                json.dump(empty_result, f, indent=2)
            return empty_result

        if not os.path.exists(model_path):
            logger.warning(f"  Skipping {entry_dir}: missing model.cif")
            with open(output_path, 'w') as f:
                json.dump(empty_result, f, indent=2)
            return empty_result

        if not self._check_merizo():
            logger.info(f"   Merizo unavailable, skipping domain segmentation")
            empty_result["method"] = "fallback_unavailable"
            with open(output_path, 'w') as f:
                json.dump(empty_result, f, indent=2)
            return empty_result

        try:
            # Phase 1: run Merizo on the ASU (one protein chain at a time)
            asu_domain_map = {}
            next_dom_id = 1

            with tempfile.TemporaryDirectory() as tmpdir:
                # mmCIF → PDB
                pdb_path = os.path.join(tmpdir, "input.pdb")
                self._cif_to_pdb(model_path, pdb_path)

                # Enumerate protein chains in the ASU
                st = gemmi.read_structure(pdb_path)
                asu_chains = []
                for chain in st[0]:
                    has_protein = any(
                        gemmi.find_tabulated_residue(res.name).kind == gemmi.ResidueKind.AA
                        for res in chain
                    )
                    if has_protein:
                        asu_chains.append(chain.name)

                logger.info(f"   Protein chains in ASU: {asu_chains}")

                # Run Merizo for each chain
                for chain_name in asu_chains:
                    # Use different file names to avoid Merizo output directory conflicts
                    chain_pdb = os.path.join(tmpdir, f"chain_{chain_name}.pdb")
                    shutil.copy2(pdb_path, chain_pdb)

                    merizo_out = self._run_merizo(
                        chain_pdb, tmpdir, pdb_chain=chain_name
                    )
                    if merizo_out is None:
                        continue

                    chain_map, _, _ = self._parse_merizo_output(
                        merizo_out, f"chain_{chain_name}", target_chain=chain_name
                    )
                    if not chain_map:
                        continue

                    # Remap domain IDs to be globally unique
                    remap = {}
                    for (ch, resseq), dom_id in chain_map.items():
                        if dom_id not in remap:
                            remap[dom_id] = next_dom_id
                            next_dom_id += 1
                        asu_domain_map[(chain_name, resseq)] = remap[dom_id]

                    logger.info(f"     Chain {chain_name}: {len(remap)} domains, "
                                f"{len(chain_map)} residues")

            n_asu_domains = next_dom_id - 1

            if n_asu_domains == 0:
                logger.warning(f"  No domain assignments found in the ASU")
                empty_result["method"] = "fallback_no_domains"
                with open(output_path, 'w') as f:
                    json.dump(empty_result, f, indent=2)
                return empty_result

            # Phase 2: expand to the assembly (increment domain IDs per copy)
            expanded_map, total_domains = self._expand_domains_to_assembly(
                model_path, asu_domain_map, n_asu_domains
            )

            # Phase 3: serialize output
            domains_serializable = {}
            for (chain, resseq), dom_id in expanded_map.items():
                key = f"{chain}_{resseq}"
                domains_serializable[key] = dom_id

            # Build boundary information
            boundaries = {}
            dom_residues = {}
            for (chain, resseq), dom_id in expanded_map.items():
                if dom_id not in dom_residues:
                    dom_residues[dom_id] = {"chain": chain, "residues": []}
                dom_residues[dom_id]["residues"].append(resseq)
            for dom_id, info in dom_residues.items():
                boundaries[str(dom_id)] = {
                    "chain": info["chain"],
                    "start": min(info["residues"]),
                    "end": max(info["residues"]),
                    "n_residues": len(info["residues"]),
                }

            domain_data = {
                "n_domains": total_domains,
                "n_asu_domains": n_asu_domains,
                "domains": domains_serializable,
                "domain_boundaries": boundaries,
                "method": "merizo",
            }

            with open(output_path, 'w') as f:
                json.dump(domain_data, f, indent=2)
            logger.info(f"   Domain segmentation completed: ASU {n_asu_domains} domains → "
                        f"assembly {total_domains} domains → {output_path}")
            return domain_data

        except Exception as e:
            logger.error(f"  Domain segmentation error: {e}", exc_info=True)
            empty_result["method"] = "fallback_error"
            with open(output_path, 'w') as f:
                json.dump(empty_result, f, indent=2)
            return empty_result

    def run(self, entry_dirs):
        """Run domain segmentation for all entries"""
        results = []
        for entry_dir in entry_dirs:
            logger.info(f"   Domain segmentation: {entry_dir}")
            try:
                data = self.segment_entry(entry_dir)
                results.append({"entry_dir": entry_dir, "data": data})
            except Exception as e:
                logger.error(f"  Domain segmentation failed: {e}", exc_info=True)

        logger.info(f"   Domain segmentation completed: {len(results)} entries")
        return results