# Cryo-EM Map-Model Alignment Pipeline

A processing pipeline for cryo-EM density maps and atomic models, generating training data for deep learning-based map-model alignment.

## Overview

This pipeline processes cryo-EM entries from EMDB/PDB to produce:
- Normalized density maps
- 8-channel voxel correspondence labels (segment, atom type, amino acid, secondary structure, Q-score, chain, domain, interface)
- Simulated density maps for denoising training
- Quality metrics and tier classification (Gold/Silver/Bronze/Reject)

## Features

- **Complete Processing Chain**: Download → Resample → Normalize → QC → Domain Segmentation → Labeling → Enhancement
- **CA-Only Labeling Paradigm**: Semantic labels at CA positions to reduce noise
- **Bio-Assembly Expansion**: Supports oligomeric structures
- **Quality Tiers**: Automatic classification based on resolution, CC_mask, and Q-score
- **Parallel Processing**: Multi-worker batch processing with per-entry logging

## Requirements

### Python Dependencies
```bash
pip install gemmi scipy numpy mrcfile biopython requests pandas tqdm
```

### External Tools
- **PHENIX**: For `phenix.map_model_cc` (map-model correlation calculation)
- **ChimeraX**: For `molmap` command (simulated density generation)
- **Merizo**: For protein domain segmentation ([https://github.com/psipred/Merizo](https://github.com/psipred/Merizo))

## Quick Start

### Single Entry Processing

Process a single cryo-EM entry:

```bash
python process_single.py \
    --emdb EMD-31083 \
    --pdb 7EFC \
    --output-dir /path/to/output \
    --resolution 1.70
```

### Batch Processing

Process multiple entries from link check report:

```bash
python process_batch.py \
    --csv link_check_report.csv \
    --output-dir /path/to/output \
    --workers 4
```

The CSV should contain columns: `emdb_id`, `pdb_id`, `resolution`, `overall_status`. Only entries with `overall_status=available` are processed.

## Pipeline Steps

1. **Retrieval**: Download EMDB maps and PDB models
2. **Resample**: Resample to target voxel size (default 1.0Å)
3. **Normalization**: Percentile normalization (98th percentile)
4. **Alignment QC**: Calculate CC_mask and Q-scores using PHENIX
5. **Domain Segmentation**: Split structure into structural domains using Merizo
6. **Correspondence Labeling**: Generate 8-label voxel annotations
7. **Enhancement**: Create simulated density maps using ChimeraX molmap
8. **Tier Classification**: Assign Gold/Silver/Bronze/Reject tiers

## Output Structure

Each entry produces:

```
EMD-XXXXX_YYYYY/
├── map_normalized.mrc          # Normalized experimental density
├── model.cif                   # Atomic model
├── metadata.json               # Entry metadata
├── qc_metrics.json             # Quality metrics (CC_mask, Q-score, tier)
├── cc_per_residue.json         # Per-residue correlation
├── qscores.json                # Per-atom Q-scores
├── domain_assignment.json      # Domain segmentation results
├── mol_map.mrc                 # Simulated density map
├── mol_map_normalized.mrc      # Normalized simulated map
├── label_segment.mrc           # Label 1: Protein mask (0/1)
├── label_atom.mrc              # Label 2: Atom type (CA=1,C=2,N=3,O=4,CB=5)
├── label_aa.mrc                # Label 3: Amino acid type (1-20)
├── label_ss.mrc                # Label 4: Secondary structure (1=helix,2=strand,3=coil)
├── label_qscore.mrc            # Label 5: Q-score confidence
├── label_chain.mrc             # Label 6: Chain ID
├── label_domain.mrc            # Label 7: Domain ID
├── label_interface.mrc         # Label 8: Interface residues (0/1)
├── labeling_stats.json         # Labeling statistics
└── processing.log              # Processing log for this entry
```

## Tier Classification Criteria

Tier classification uses **resolution-binned thresholds** with a fallback (downgrade) strategy:

### Hard Reject (Clearly Unusable)
- Resolution > 6.0Å, OR
- CC_mask < 0.40, OR  
- Q-score median < 0.15

### Tier Thresholds by Resolution Band

| Tier | Resolution Band | CC_mask | Q-score |
|------|-----------------|---------|---------|
| **Gold** | 1.0-2.5Å | ≥ 0.75 | ≥ 0.65 |
| **Silver** | 1.0-2.5Å | ≥ 0.65 | ≥ 0.50 |
| | 2.5-3.5Å | ≥ 0.70 | ≥ 0.50 |
| **Bronze** | 1.0-2.5Å | ≥ 0.55 | ≥ 0.35 |
| | 2.5-3.5Å | ≥ 0.60 | ≥ 0.35 |
| | 3.5-4.5Å | ≥ 0.60 | ≥ 0.35 |
| | 4.5-5.0Å | ≥ 0.50 | ≥ 0.25 |
| | 5.0-6.0Å | ≥ 0.45 | ≥ 0.18 |

### Classification Strategy
1. Check hard reject conditions first
2. Try Gold thresholds for the entry's resolution band
3. If not satisfied, fall back to Silver
4. If not satisfied, fall back to Bronze
5. Else reject

This ensures entries are classified by the best matching tier for their resolution range.

## Project Structure

```
├── process_single.py           # Single entry processing
├── process_batch.py            # Batch processing with parallel workers
├── check_download_links.py     # Verify EMDB/PDB link availability
├── pipeline/                   # Processing modules
│   ├── retrieval.py            # Data download
│   ├── resample.py             # Map resampling
│   ├── normalization.py        # Percentile normalization
│   ├── alignment_qc.py         # Quality metrics (PHENIX)
│   ├── domain.py               # Domain segmentation (Merizo)
│   ├── correspondence.py       # Voxel labeling (8 channels)
│   ├── enhancement.py          # Simulated density (ChimeraX)
│   ├── qscore.py               # Q-score calculation
│   ├── interface.py            # Interface detection
│   ├── bio_assembly.py         # Bio-assembly expansion
│   ├── classifier.py           # Tier classification
│   └── ...
├── configs/
│   └── default.yaml            # Default configuration
└── tools/                      # External tools (Merizo)
```

## Logging

- **Main log**: Console output from `process_batch.py` shows mainprogress
- **Per-entry logs**: Each entry directory contains `processing.log` with detailed step-by-step output

## License

MIT License
