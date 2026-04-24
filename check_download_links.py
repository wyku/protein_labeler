#!/usr/bin/env python
"""
Check EMDB/PDB download links availability (Multi-process version)

Verify download URLs for each entry in CSV without actually downloading.
Generate a report CSV with link status.

Usage:
    python check_download_links.py --csv EMDB_search_results_filtered.csv
    python check_download_links.py --csv EMDB_search_results_filtered.csv --workers 8 --output link_status.csv
"""
import os
import sys
import csv
import time
import argparse
import logging
import requests
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger('check_links')


def parse_emdb_id(emdb_id):
    """Normalize EMDB ID format to EMD-XXXXX"""
    emdb_id = emdb_id.strip().upper()
    if emdb_id.startswith('EMD-'):
        return emdb_id
    elif emdb_id.startswith('EMD'):
        return f"EMD-{emdb_id[3:]}"
    else:
        return f"EMD-{emdb_id}"


def check_emdb_link(emdb_id, timeout=10):
    """Check if EMDB density map link is accessible"""
    emdb_num = emdb_id.replace("EMD-", "").replace("emd-", "")
    url = f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{emdb_num}/map/emd_{emdb_num}.map.gz"
    
    try:
        resp = requests.head(url, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200:
            size = resp.headers.get('content-length', 'unknown')
            return True, size, url
        else:
            return False, f"HTTP {resp.status_code}", url
    except requests.exceptions.Timeout:
        return False, "Timeout", url
    except requests.exceptions.ConnectionError:
        return False, "Connection Error", url
    except Exception as e:
        return False, str(e), url


def check_pdb_link(pdb_id, timeout=10):
    """Check if PDB model link is accessible"""
    url = f"https://files.rcsb.org/download/{pdb_id.lower()}.cif"
    
    try:
        resp = requests.head(url, timeout=timeout, allow_redirects=True)
        if resp.status_code == 200:
            size = resp.headers.get('content-length', 'unknown')
            return True, size, url
        else:
            return False, f"HTTP {resp.status_code}", url
    except requests.exceptions.Timeout:
        return False, "Timeout", url
    except requests.exceptions.ConnectionError:
        return False, "Connection Error", url
    except Exception as e:
        return False, str(e), url


def check_single_entry(args):
    """
    Worker function to check a single entry.
    Must be at module level for multiprocessing to work.
    """
    row, delay, timeout = args
    
    emdb_id_raw = row.get('emdb_id', '').strip()
    pdb_id_raw = row.get('fitted_pdbs', '').strip()
    resolution = row.get('resolution', '').strip()
    
    if not emdb_id_raw or not pdb_id_raw:
        return None
    
    emdb_id = parse_emdb_id(emdb_id_raw)
    pdb_id = pdb_id_raw.upper()
    
    # Check EMDB link
    emdb_ok, emdb_size, emdb_url = check_emdb_link(emdb_id, timeout)
    
    # Delay to be polite
    if delay > 0:
        time.sleep(delay)
    
    # Check PDB link
    pdb_ok, pdb_size, pdb_url = check_pdb_link(pdb_id, timeout)
    
    # Determine overall status
    if emdb_ok and pdb_ok:
        status = "available"
    elif emdb_ok and not pdb_ok:
        status = "pdb_missing"
    elif not emdb_ok and pdb_ok:
        status = "emdb_missing"
    else:
        status = "both_missing"
    
    return {
        'emdb_id': emdb_id,
        'pdb_id': pdb_id,
        'resolution': resolution,
        'emdb_available': emdb_ok,
        'emdb_size': emdb_size,
        'emdb_url': emdb_url,
        'pdb_available': pdb_ok,
        'pdb_size': pdb_size,
        'pdb_url': pdb_url,
        'overall_status': status
    }


def main():
    parser = argparse.ArgumentParser(
        description='Check EMDB/PDB download link availability (Multi-process)',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--csv', required=True, help='Input CSV file path')
    parser.add_argument('--output', default='link_check_report_test.csv', help='Output CSV file path')
    parser.add_argument('--delay', type=float, default=0.1, help='Delay between requests per worker (seconds)')
    parser.add_argument('--timeout', type=float, default=10, help='Request timeout (seconds)')
    parser.add_argument('--workers', type=int, default=None, help=f'Number of parallel workers (default: {cpu_count()})')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.csv):
        logger.error(f"CSV file not found: {args.csv}")
        sys.exit(1)
    
    # Determine number of workers
    num_workers = args.workers if args.workers is not None else cpu_count()
    logger.info(f"Using {num_workers} workers")
    
    # Read input CSV
    entries = []
    with open(args.csv, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            entries.append(row)
    
    logger.info(f"Loaded {len(entries)} entries from {args.csv}")
    
    # Prepare arguments for workers
    worker_args = [(row, args.delay, args.timeout) for row in entries]
    
    # Process entries in parallel with progress bar
    results = []
    
    with Pool(processes=num_workers) as pool:
        # Use imap_unordered to get results as they complete
        for result in tqdm(
            pool.imap_unordered(check_single_entry, worker_args),
            total=len(entries),
            desc="Checking links",
            unit="entry"
        ):
            if result is not None:
                results.append(result)
    
    # Write output CSV
    if results:
        fieldnames = [
            'emdb_id', 'pdb_id', 'resolution',
            'emdb_available', 'emdb_size', 'emdb_url',
            'pdb_available', 'pdb_size', 'pdb_url',
            'overall_status'
        ]
        
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        logger.info(f"\nReport saved to: {args.output}")
    
    # Summary
    available = sum(1 for r in results if r['overall_status'] == 'available')
    emdb_only = sum(1 for r in results if r['overall_status'] == 'emdb_missing')
    pdb_only = sum(1 for r in results if r['overall_status'] == 'pdb_missing')
    both_missing = sum(1 for r in results if r['overall_status'] == 'both_missing')
    
    logger.info("\n" + "=" * 60)
    logger.info("Link Check Summary")
    logger.info("=" * 60)
    logger.info(f"Total checked: {len(results)}")
    logger.info(f"Both available: {available}")
    logger.info(f"EMDB only (PDB missing): {emdb_only}")
    logger.info(f"PDB only (EMDB missing): {pdb_only}")
    logger.info(f"Both missing: {both_missing}")


if __name__ == '__main__':
    main()
