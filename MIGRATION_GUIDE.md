# Migration Guide: Data Path Updates

This document summarizes the data path changes made to simplify the Wiki-R1 setup process.

## Overview

All data paths have been updated to use a simplified `data/annotation/` structure instead of the previous `data/kivqa_data/` nested structure.

## What Changed

### 1. Data Directory Structure

**Before (Old):**
```
data/kivqa_data/
├── intermediate_data/final_data/
│   └── merge_...json
├── annotation/
│   ├── final_related_KB_reflectiVA_v2.json
│   └── oven_id2path.json
├── cache_KB_sim/
│   └── final_data_v2_kb_sim.json
└── source/
    └── (images)
```

**After (New):**
```
data/
├── annotation/
│   ├── merge_...json
│   ├── final_related_KB_reflectiVA_v2.json
│   ├── oven_id2path.json
│   ├── final_data_v2_kb_sim.json
│   └── ... (all JSON files)
└── source/
    └── (images)
```

### 2. Updated Files

#### A. Training Script: `exps/train_wiki_r1.sh`

**Line 77** - KB similarity path:
```bash
# Old
kb_path=data/kivqa_data/cache_KB_sim/final_data_v2_kb_sim.json

# New
kb_path=data/annotation/final_data_v2_kb_sim.json
```

#### B. Config File: `recipe/dapo/src/config/curriculum_trainer_infoseek_evqa.yaml`

**Lines 24, 27-30** - All data paths:
```yaml
# Old
train_files: data/kivqa_data/intermediate_data/final_data/merge_...json
val_files: data/kivqa_data/intermediate_data/infoseek_test_...json
kb_file: data/kivqa_data/annotation/final_related_KB_reflectiVA_v2.json
oven_id2path_path: data/kivqa_data/annotation/oven_id2path.json

# New
train_files: data/annotation/merge_...json
val_files: data/annotation/infoseek_test_...json
kb_file: data/annotation/final_related_KB_reflectiVA_v2.json
oven_id2path_path: data/annotation/oven_id2path.json
```

#### C. Dataset Code: `verl/utils/dataset/rl_dataset.py`

**Lines 382, 799, 1226, 1654, 2093, 2631** - Image path prefix:
```python
# Old
img_path = os.path.join('data/kivqa_data/source', img_path)

# New
img_path = os.path.join('data/source', img_path)
```

### 3. New Documentation

Added three new documentation files:

1. **`DATASET_CARD.md`**: Comprehensive dataset documentation for HuggingFace
2. **`QUICKSTART.md`**: Step-by-step quick start guide
3. **`MIGRATION_GUIDE.md`**: This file

### 4. Updated README.md

- Added HuggingFace dataset link: `https://huggingface.co/datasets/Artanic30/Wiki_R1_Train`
- Updated download instructions
- Simplified data organization steps
- Added quick links section

## Migration Steps for Existing Users

If you already have data organized in the old structure, you can migrate using:

```bash
# Option 1: Create symbolic links (recommended)
mkdir -p data/annotation
ln -s ../kivqa_data/intermediate_data/final_data/merge_*.json data/annotation/
ln -s ../kivqa_data/annotation/*.json data/annotation/
ln -s ../kivqa_data/cache_KB_sim/*.json data/annotation/
# Images can stay at data/kivqa_data/source/ with a symlink
ln -s kivqa_data/source data/source

# Option 2: Move files (permanent)
mkdir -p data/annotation
mv data/kivqa_data/intermediate_data/final_data/*.json data/annotation/
mv data/kivqa_data/annotation/*.json data/annotation/
mv data/kivqa_data/cache_KB_sim/*.json data/annotation/
mv data/kivqa_data/source data/source
```

## For New Users

Simply follow the updated instructions in [QUICKSTART.md](QUICKSTART.md):

```bash
# Download all annotations to the new location
huggingface-cli download Artanic30/Wiki_R1_Train --repo-type dataset --local-dir ./data/annotation
```

## Backward Compatibility

**Important**: The old path structure is no longer supported. All configurations now expect the new `data/annotation/` structure.

## Verification

After migration or fresh setup, verify your data structure:

```bash
# Check annotations
ls data/annotation/*.json

# Check images
ls data/source/

# Should output the list of JSON files and image directories
```

## Questions?

If you encounter any issues during migration:
1. Verify all JSON files are in `data/annotation/`
2. Verify images are accessible at `data/source/`
3. Check that symbolic links (if used) are not broken
4. Refer to [QUICKSTART.md](QUICKSTART.md) for the expected structure
