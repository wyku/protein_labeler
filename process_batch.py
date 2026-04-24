#!/usr/bin/env python
"""
Cryo-EM Batch Processing Script
"""
import os
import sys
import json
import time
import argparse
import logging
import multiprocessing as mp
from functools import partial

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from process_single import process_entry, parse_emdb_id

EXPECTED_FILES = [
    "map_normalized.mrc", "model.cif", "metadata.json",
    "qc_metrics.json", "cc_per_residue.json",
    "domain_assignment.json", "qscores.json",
    "mol_map.mrc", "mol_map_normalized.mrc",
    "label_segment.mrc", "label_atom.mrc", "label_aa.mrc", "label_ss.mrc",
    "label_qscore.mrc", "label_chain.mrc", "label_domain.mrc", "label_interface.mrc",
    "labeling_stats.json",
]


def setup_entry_logger(entry_dir, entry_name):
    """Setup a file-only logger for each entry and configure pipeline loggers."""
    log_file = os.path.join(entry_dir, "processing.log")
    handler = logging.FileHandler(log_file, mode="w")
    handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handler.setFormatter(formatter)
    
    # Configure entry-specific logger
    entry_logger = logging.getLogger(f"entry.{entry_name}")
    entry_logger.setLevel(logging.DEBUG)
    entry_logger.handlers = []
    entry_logger.propagate = False
    entry_logger.addHandler(handler)
    
    # Configure pipeline module loggers to use the same file handler
    for module_name in ['pipeline.retrieval', 'pipeline.resample', 'pipeline.normalization',
                        'pipeline.alignment_qc', 'pipeline.domain', 'pipeline.correspondence',
                        'pipeline.enhancement', 'pipeline.classifier', 'pipeline.bio_assembly',
                        'pipeline.qscore', 'pipeline.interface']:
        module_logger = logging.getLogger(module_name)
        module_logger.setLevel(logging.DEBUG)
        module_logger.handlers = [handler]
        module_logger.propagate = False
    
    return entry_logger


def check_entry_complete(entry_dir):
    if not os.path.isdir(entry_dir):
        return False, EXPECTED_FILES
    missing = [f for f in EXPECTED_FILES if not os.path.exists(os.path.join(entry_dir, f))]
    return len(missing) == 0, missing


def process_one_row(row, output_dir):
    """Process a single row - runs in worker process."""
    emdb_id_raw = row.get("emdb_id", "").strip()
    pdb_id_raw = row.get("pdb_id", "").strip()
    resolution = row.get("resolution", None)
    
    if not emdb_id_raw or not pdb_id_raw:
        return {"status": "fail", "emdb_id": emdb_id_raw, "pdb_id": pdb_id_raw, 
                "error": "Missing ID"}
    
    emdb_id = parse_emdb_id(emdb_id_raw)
    pdb_id = pdb_id_raw.upper()
    entry_name = f"{emdb_id}_{pdb_id}"
    entry_dir = os.path.join(output_dir, entry_name)
    
    os.makedirs(entry_dir, exist_ok=True)
    entry_logger = setup_entry_logger(entry_dir, entry_name)
    
    entry_logger.info("=" * 60)
    entry_logger.info(f"Starting: {entry_name}, Resolution: {resolution}A")
    entry_logger.info("=" * 60)
    
    is_complete, missing_files = check_entry_complete(entry_dir)
    if is_complete:
        entry_logger.info("Already complete, skipping")
        return {"status": "skip", "emdb_id": emdb_id, "pdb_id": pdb_id}
    
    start_time = time.time()
    try:
        result_dir = process_entry(emdb_id, pdb_id, output_dir, resolution, entry_logger=entry_logger, quiet=True)
        elapsed = time.time() - start_time
        
        if result_dir:
            is_complete, missing_files = check_entry_complete(result_dir)
            entry_logger.info(f"Done in {elapsed:.1f}s, complete={is_complete}")
            
            if is_complete:
                return {"status": "done", "emdb_id": emdb_id, "pdb_id": pdb_id, "time": elapsed}
            else:
                return {"status": "partial", "emdb_id": emdb_id, "pdb_id": pdb_id, 
                        "time": elapsed, "missing": len(missing_files)}
        else:
            entry_logger.error(f"Failed after {elapsed:.1f}s")
            return {"status": "fail", "emdb_id": emdb_id, "pdb_id": pdb_id, "time": elapsed}
    except Exception as e:
        elapsed = time.time() - start_time
        entry_logger.exception(f"Failed: {e}")
        return {"status": "fail", "emdb_id": emdb_id, "pdb_id": pdb_id, 
                "time": elapsed, "error": str(e)}


def worker_init():
    """Worker initialization - suppress console output."""
    root = logging.getLogger()
    root.handlers = []
    root.addHandler(logging.NullHandler())
    for name in list(logging.root.manager.loggerDict.keys()):
        logger = logging.getLogger(name)
        logger.handlers = []
        logger.propagate = False


def main():
    parser = argparse.ArgumentParser(description="Batch process cryo-EM entries")
    parser.add_argument("--csv", required=True, help="Link check report CSV")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
    parser.add_argument("--max-entries", type=int, default=None, help="Max entries")
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)]
    )
    logger = logging.getLogger("batch")
    
    if not os.path.exists(args.csv):
        logger.error(f"CSV not found: {args.csv}")
        sys.exit(1)
    
    df = pd.read_csv(args.csv)
    # available_df = df[df["overall_status"] == "available"]
    df["emdb_size"] = pd.to_numeric(df["emdb_size"], errors="coerce")
    available_df = df[(df["overall_status"] == "available") & (df["emdb_size"] < 1e8)]
    rows = available_df.to_dict("records")
    logger.info(f"Loaded {len(rows)} available entries")
    
    if args.max_entries and args.max_entries < len(rows):
        rows = rows[:args.max_entries]
        logger.info(f"Limited to {args.max_entries} entries")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    start_time = time.time()
    results = []
    
    if args.workers == 1:
        for row in tqdm(rows, desc="Processing", unit="entry"):
            result = process_one_row(row, args.output_dir)
            results.append(result)
    else:
        with mp.Pool(processes=args.workers, initializer=worker_init) as pool:
            func = partial(process_one_row, output_dir=args.output_dir)
            for result in tqdm(pool.imap_unordered(func, rows), 
                              total=len(rows), desc="Processing", unit="entry"):
                results.append(result)
    
    total_time = time.time() - start_time
    done = sum(1 for r in results if r["status"] == "done")
    skip = sum(1 for r in results if r["status"] == "skip")
    partial_count = sum(1 for r in results if r["status"] == "partial")
    fail = sum(1 for r in results if r["status"] == "fail")
    
    logger.info("=" * 50)
    logger.info(f"Done: {done}, Skip: {skip}, Partial: {partial_count}, Fail: {fail}")
    logger.info(f"Total time: {total_time:.1f}s")
    
    report_path = os.path.join(args.output_dir, "batch_report.json")
    with open(report_path, "w") as f:
        json.dump({"results": results}, f, indent=2)
    logger.info(f"Report: {report_path}")


if __name__ == "__main__":
    main()
