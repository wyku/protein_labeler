"""
Module 1: Retrieval - Download cryo-EM data from EMDB/RCSB

Functions:
- Download density maps (.map/.mrc) and atomic models (.cif)
- Fetch resolution information
"""
import os
import json
import gzip
import shutil
import logging
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Retriever:
    """Download cryo-EM data from EMDB and RCSB"""

    def __init__(self, config, quiet=False):
        self.config = config
        self.emdb_api = config['retrieval']['emdb_api_base']
        self.emdb_ftp = config['retrieval']['emdb_ftp_base']
        self.rcsb_api = config['retrieval']['rcsb_api_base']
        self.rcsb_download = config['retrieval']['rcsb_download_base']
        self.session = requests.Session()
        self.quiet = quiet

    def _get_resolution(self, pdb_id, emdb_num):
        """Fetch resolution from RCSB API (primary) or EMDB API (fallback)"""
        # Try RCSB first
        try:
            url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            res = data.get("rcsb_entry_info", {}).get("resolution_combined", [None])
            if res and res[0] is not None:
                return float(res[0])
        except Exception as e:
            logger.debug(f"RCSB resolution fetch failed: {e}")

        # Fallback to EMDB
        try:
            url = f"{self.emdb_api}/entry/EMD-{emdb_num}"
            resp = self.session.get(url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            res = data.get("map", {}).get("resolution", {}).get("value")
            if res is not None:
                return float(res)
        except Exception as e:
            logger.debug(f"EMDB resolution fetch failed: {e}")

        return None

    def download_entry(self, entry, output_dir):
        """
        Download density map and atomic model for one entry.
        entry: {"pdb_id": "XXXX", "emdb_id": "EMD-XXXX", "resolution": optional}
        output_dir: required output directory path
        """
        pdb_id = entry["pdb_id"]
        emdb_id = entry["emdb_id"]
        emdb_num = emdb_id.replace("EMD-", "").replace("emd-", "")
        emdb_id_std = f"EMD-{emdb_num}"

        entry_dir = os.path.join(output_dir, f"{emdb_id_std}_{pdb_id}")
        os.makedirs(entry_dir, exist_ok=True)

        # Get resolution
        resolution = entry.get("resolution")
        if resolution is None:
            resolution = self._get_resolution(pdb_id, emdb_num)
            if resolution is not None:
                logger.info(f"   Resolution: {resolution:.2f}A")

        # Save metadata
        metadata = dict(entry)
        if resolution is not None:
            metadata["resolution"] = resolution
        meta_path = os.path.join(entry_dir, "metadata.json")
        with open(meta_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        # Download files
        map_ok = self._download_map(emdb_num, entry_dir)
        model_ok = self._download_model(pdb_id, entry_dir)

        if map_ok and model_ok:
            logger.info(f"OK {emdb_id_std}/{pdb_id} download complete")
            return entry_dir
        else:
            logger.warning(f"FAIL {emdb_id_std}/{pdb_id} incomplete (map={map_ok}, model={model_ok})")
            return None

    def _download_map(self, emdb_num, entry_dir):
        """Download EMDB density map"""
        map_path = os.path.join(entry_dir, "raw_map.map.gz")
        map_final = os.path.join(entry_dir, "raw_map.map")

        if os.path.exists(map_final):
            logger.info(f"   Map exists, skip: {map_final}")
            return True

        url = f"{self.emdb_ftp}/EMD-{emdb_num}/map/emd_{emdb_num}.map.gz"
        logger.info(f"   Download map: {url}")

        try:
            resp = self.session.get(url, stream=True, timeout=120)
            resp.raise_for_status()
            total = int(resp.headers.get('content-length', 0))
            with open(map_path, 'wb') as f:
                if self.quiet:
                    for chunk in resp.iter_content(chunk_size=8192):
                        f.write(chunk)
                else:
                    with tqdm(total=total, unit='B', unit_scale=True, desc=f"Map_{emdb_num}") as pbar:
                        for chunk in resp.iter_content(chunk_size=8192):
                            f.write(chunk)
                            pbar.update(len(chunk))
            # Decompress
            with gzip.open(map_path, 'rb') as f_in:
                with open(map_final, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            os.remove(map_path)
            return True
        except Exception as e:
            logger.error(f"  Map download failed: {e}")
            for p in [map_path, map_final]:
                if os.path.exists(p):
                    os.remove(p)
            return False

    def _download_model(self, pdb_id, entry_dir):
        """Download RCSB atomic model (mmCIF format)"""
        model_path = os.path.join(entry_dir, "model.cif")

        if os.path.exists(model_path):
            logger.info(f"   Model exists, skip: {model_path}")
            return True

        url = f"{self.rcsb_download}/{pdb_id.lower()}.cif"
        logger.info(f"   Download model: {url}")

        try:
            resp = self.session.get(url, timeout=60)
            resp.raise_for_status()
            with open(model_path, 'wb') as f:
                f.write(resp.content)
            return True
        except Exception as e:
            logger.error(f"  Model download failed: {e}")
            if os.path.exists(model_path):
                os.remove(model_path)
            return False

    def update_existing_metadata(self, entry_dirs):
        """Backfill resolution for existing entries missing it"""
        updated = 0
        for entry_dir in entry_dirs:
            meta_path = os.path.join(entry_dir, "metadata.json")
            if not os.path.exists(meta_path):
                continue
            with open(meta_path, 'r') as f:
                meta = json.load(f)
            if "resolution" in meta and meta["resolution"] is not None:
                continue

            pdb_id = meta.get("pdb_id", "")
            emdb_id = meta.get("emdb_id", "")
            emdb_num = emdb_id.replace("EMD-", "").replace("emd-", "")
            resolution = self._get_resolution(pdb_id, emdb_num)
            if resolution is not None:
                meta["resolution"] = resolution
                with open(meta_path, 'w') as f:
                    json.dump(meta, f, indent=2)
                logger.info(f"   Updated {os.path.basename(entry_dir)} resolution: {resolution:.2f}A")
                updated += 1

        logger.info(f"Resolution backfill: {updated} entries updated")
        return updated
