#!/usr/bin/env python
"""
Cryo-EM Single Entry Processing Script
Process a single cryo-EM entry from EMDB/PDB.
Usage:
    python process_single.py --emdb EMD-31083 --pdb 7EFC --output-dir absolute/path/to/output
    python process_single.py --emdb 31083 --pdb 7EFC --resolution 1.70 --output-dir absolute/path/to/output
"""
import os
import sys
import time
import json
import argparse
import logging

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.retrieval import Retriever
from pipeline.resample import Resampler
from pipeline.normalization import Normalizer
from pipeline.alignment_qc import AlignmentQC
from pipeline.domain import DomainSegmenter
from pipeline.correspondence import CorrespondenceLabeler
from pipeline.enhancement import EnhancementLabeler
from pipeline.classifier import classify_tier
from pipeline.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger('single')


def parse_emdb_id(emdb_id):
    """Normalize EMDB ID format to EMD-XXXXX"""
    emdb_id = emdb_id.strip().upper()
    if emdb_id.startswith('EMD-'):
        return emdb_id
    elif emdb_id.startswith('EMD'):
        return f"EMD-{emdb_id[3:]}"
    else:
        return f"EMD-{emdb_id}"


def build_config(output_dir, resolution=None):
    """Build config from default.yaml with runtime overrides."""
    config = load_config()
    
    # Override with runtime parameters
    config['paths']['output_dir'] = output_dir
    if resolution:
        config['alignment_qc']['default_resolution'] = resolution
    
    return config


def process_entry(emdb_id, pdb_id, output_dir, resolution=None, entry_logger=None, quiet=False):
    """Process a single cryo-EM entry.
    
    Args:
        emdb_id: EMDB ID
        pdb_id: PDB ID
        output_dir: Output directory
        resolution: Optional resolution override
        entry_logger: Optional logger to use (for batch processing). If None, uses default logger.
        quiet: If True, suppress download progress bars (for batch processing).
    """
    # Use provided logger or default
    log = entry_logger if entry_logger else logger
    
    start_time = time.time()
    
    emdb_id = parse_emdb_id(emdb_id)
    pdb_id = pdb_id.strip().upper()
    
    log.info("=" * 60)
    log.info(f"Processing: {emdb_id} / {pdb_id}")
    log.info("=" * 60)
    
    config = build_config(output_dir, resolution)
    os.makedirs(output_dir, exist_ok=True)
    log.info(f"Output directory: {output_dir}")
    
    # Step 1: Download
    log.info("\n" + "=" * 50)
    log.info("Step 1: Retrieval")
    log.info("=" * 50)
    
    retriever = Retriever(config, quiet=quiet)
    entry_info = {"pdb_id": pdb_id, "emdb_id": emdb_id, "resolution": resolution}
    result_dir = retriever.download_entry(entry_info, output_dir=output_dir)
    
    if result_dir is None:
        logger.error(f"Download failed: {emdb_id}/{pdb_id}")
        return None
    
    retriever.update_existing_metadata([result_dir])
    entry_dirs = [result_dir]
    
    # Step 2: Resample
    log.info("\n" + "=" * 50)
    log.info("Step 2: Resample")
    log.info("=" * 50)
    resampler = Resampler(config)
    resampler.run(entry_dirs)
    
    # Step 3: Normalize
    log.info("\n" + "=" * 50)
    log.info("Step 3: Normalization")
    log.info("=" * 50)
    normalizer = Normalizer(config)
    normalizer.run(entry_dirs)
    
    # Step 4: QC (uses phenix.map_model_cc)
    log.info("\n" + "=" * 50)
    log.info("Step 4: Alignment & QC")
    log.info("=" * 50)
    aligner = AlignmentQC(config)
    results = aligner.run(entry_dirs)
    
    if results:
        for r in results:
            logger.info(f"  CC_mask: {r['metrics'].get('cc_mask', 'N/A'):.4f}, "
                       f"Q-score: {r['metrics'].get('q_score_mean', 'N/A'):.4f}")
    else:
        logger.warning("QC failed, but continuing with processing")
    
    # Step 5: Domain
    log.info("\n" + "=" * 50)
    log.info("Step 5: Domain Segmentation")
    log.info("=" * 50)
    segmenter = DomainSegmenter(config)
    domain_results = segmenter.run(entry_dirs)
    for dr in domain_results:
        logger.info(f"  {dr['data'].get('n_domains', 0)} domains")
    
    # Step 6: Labeling
    log.info("\n" + "=" * 50)
    log.info("Step 6: Correspondence Labeling")
    log.info("=" * 50)
    labeler = CorrespondenceLabeler(config)
    labeler.run(entry_dirs)
    
    # Step 7: Enhancement (uses ChimeraX molmap)
    log.info("\n" + "=" * 50)
    log.info("Step 7: Enhancement Labeling")
    log.info("=" * 50)
    enhancer = EnhancementLabeler(config)
    enhancer.run(entry_dirs)

    # Step 8: Tier Classification
    log.info("\n" + "=" * 50)
    log.info("Step 8: Tier Classification")
    log.info("=" * 50)
    for entry_dir in entry_dirs:
        tier = classify_tier(entry_dir, config.get('tiers', {}))
        # Save tier info to qc_metrics.json
        qc_path = os.path.join(entry_dir, "qc_metrics.json")
        if os.path.exists(qc_path):
            with open(qc_path, 'r') as f:
                qc = json.load(f)
            qc['tier'] = tier
            with open(qc_path, 'w') as f:
                json.dump(qc, f, indent=2)
        logger.info(f"  {os.path.basename(entry_dir)}: {tier.upper()}")
    
    # Summary
    total_time = time.time() - start_time
    log.info("\n" + "=" * 60)
    log.info("Complete!")
    log.info("=" * 60)
    log.info(f"Time: {total_time:.1f}s")
    log.info(f"Output: {result_dir}")
    
    return result_dir


def main():
    parser = argparse.ArgumentParser(
        description='Process a single cryo-EM entry',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument('--emdb', required=True, help='EMDB ID (EMD-11638 or 11638)')
    parser.add_argument('--pdb', required=True, help='PDB ID (7A4M)')
    parser.add_argument('--output-dir', required=True, help='Output directory path (absolute path)')
    parser.add_argument('--resolution', type=float, default=None, help='Resolution')
    
    args = parser.parse_args()
    
    result = process_entry(args.emdb, args.pdb, args.output_dir, args.resolution)
    
    sys.exit(0 if result else 1)


if __name__ == '__main__':
    main()
