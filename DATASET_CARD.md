# Wiki-R1 Training Dataset

**Dataset Link**: [https://huggingface.co/datasets/Artanic30/Wiki_R1_Train](https://huggingface.co/datasets/Artanic30/Wiki_R1_Train)

## Overview

This dataset contains training annotations and auxiliary files for the Wiki-R1 project, a reinforcement learning framework for Knowledge-Intensive Visual Question Answering (KIVQA). The dataset combines Infoseek and EVQA data with knowledge base retrieval and label propagation support.

## Dataset Structure

The dataset consists of the following JSON annotation files:

### 📁 Main Training Data

| File | Size | Description |
|------|------|-------------|
| `merge_infoseek_train_filtered_balance_sample20k_top5_and_evqa_train_sample20k_top5_w_I2T.json` | 330 M | **Primary training set** combining 20k Infoseek samples + 20k EVQA samples. Each entry contains: <br>- Question and answer pairs<br>- Top-5 retrieved KB candidates<br>- Image metadata (OVEN IDs)<br>- Entity information for curriculum learning |

### 📁 Knowledge Base & Entity Mapping

| File | Size | Description |
|------|------|-------------|
| `final_related_KB_reflectiVA_v2.json` | 5.9 GB | **Knowledge base entries** containing: <br>- Wikipedia URLs<br>- Entity descriptions and text<br>- Visual-textual alignment metadata<br>Used for entity grounding and answer verification |
| `oven_id2path.json` | 299 M | **Image path mapping** that maps OVEN dataset image IDs to local file paths. Required for loading visual data during training. |

### 📁 Label Propagation & Similarity Matrices

| File | Size | Description |
|------|------|-------------|
| `final_data_v2_kb_sim.json` | 1.2 GB | **KB entity similarity matrix** (primary). Pre-computed pairwise similarities between knowledge base entities using CLIP embeddings. Used for label propagation to improve curriculum learning. |


## Data Format

### Training Data Format (`merge_...json`)

The training data is a **JSON array** where each entry represents a visual question-answering sample. Example structure:

```json
{
  "data_id": "infoseek_train_00734350",
  "question": "Which country does this sport come from?",
  "question_original": "Which country does this sport come from?",
  "question_type": "infoseek",
  "answer": "SCT|UK-SC|Alba|Scot|UK-SCT|SC|Scotland|Scotland, United Kingdom|Caledonia",
  "dataset_name": "infoseek",
  "dataset_image_ids": "oven_00404497",
  "wikipedia_url": "https://en.wikipedia.org/wiki/Hammer_throw",
  "wikipedia_title": "Hammer throw",
  "wikipedia_url_used_in_train": "0",
  "encyclopedic_vqa_split": "0",
  "dataset_category_id": "0",
  "evidence": "0",
  "evidence_section_id": "0",
  "evidence_section_title": "0",
  "ret": {
    "0": {
      "text": "...",
      "url": "Q34357085"
    },
    "1": {
      "text": "...",
      "url": "Q24951623"
    },
    "2": {
      "text": "...",
      "url": "https://en.wikipedia.org/wiki/Hammer_throw"
    },
    // ... up to top-10 retrieved candidates
    "gt_url": {
      "text": "...",
      "url": "https://en.wikipedia.org/wiki/Hammer_throw"
    }
  }
}
```

**Key Fields:**
- `data_id`: Unique identifier (format: `{dataset}_{split}_{id}`)
- `question`: Question text
- `answer`: Answer string (may contain multiple acceptable forms separated by `|`)
- `dataset_image_ids`: OVEN image ID (used to lookup path via `oven_id2path.json`)
- `wikipedia_url`: Ground truth Wikipedia entity URL
- `ret`: Dictionary of retrieved candidate entities with text snippets and URLs

### KB Entity Format (`final_related_KB_reflectiVA_v2.json`)

The KB file is a **JSON array** of entity objects. Example structure:

```json
{
  "kb_id": 992707,
  "url": "https://en.wikipedia.org/wiki/Khindsi_Lake",
  "title": "Khindsi Lake",
  "cate": "unseen_kb",
  "KB_text": "Khindsi Lake\nKhindsi Lake is a lake near the city of Ramtek...",
  "section_titles": ["Khindsi Lake", "References"],
  "section_texts": ["Khindsi Lake is a lake near...", "\"Rajkamal Resorts\"."],
  "image_reference_descriptions": ["Khindsi Lake"],
  "image_section_indices": [0],
  "image_urls": ["/inspurfs/group/.../image/2e7a095c-604a-3819-af9c-d58b20287a52.jpg"],
  "image_path": "/inspurfs/group/.../image/2e7a095c-604a-3819-af9c-d58b20287a52.jpg"
}
```

**Key Fields:**
- `url`: Wikipedia URL (used as primary key: `kb_dict = {_['url']: _ for _ in kb}`)
- `title`: Wikipedia page title
- `KB_text`: Concatenated text from all sections
- `section_titles` / `section_texts`: Structured content by section
- `image_reference_descriptions`: Image captions from Wikipedia
- `cate`: Category label (e.g., "unseen_kb")

### Similarity Matrix Format (`*_kb_sim.json`)

The similarity matrices are **nested dictionaries** mapping entity URLs to similar entities:

```json
{
  "https://en.wikipedia.org/wiki/Khindsi_Lake": {
    "https://en.wikipedia.org/wiki/Boating_lake": 0.32811707,
    "https://en.wikipedia.org/wiki/Ramtek": 0.31777696,
    "https://en.wikipedia.org/wiki/Little_Lake_(Peterborough)": 0.24621595,
    "https://en.wikipedia.org/wiki/Khindsi_Lake": 1.0,
    // ... more similar entities with cosine similarity scores
  },
  // ... more entities
}
```

**Structure:**
- Outer key: Source entity URL
- Inner keys: Related entity URLs
- Values: Similarity scores (0-1, with 1.0 for self-similarity)

These matrices are used for **label propagation** during curriculum learning to spread confidence scores among similar entities.

### Image Path Mapping (`oven_id2path.json`)

A **flat dictionary** mapping OVEN image IDs to relative paths:

```json
{
  "oven_00041623": "oven_images/00/oven_00041623.jpg",
  "oven_00041624": "oven_images/00/oven_00041624.jpg",
  "oven_00404497": "oven_images/04/oven_00404497.jpg",
  // ... ~2 million entries
}
```

**Usage in code:**
```python
img_path = oven_id2path[item['dataset_image_ids']]
full_path = os.path.join('data/source', img_path)
# Results in: data/source/oven_images/00/oven_00041623.jpg
```

## Usage

### Download Instructions

```bash
# Install huggingface_hub
pip install huggingface_hub

# Download all JSON files
huggingface-cli download Artanic30/Wiki_R1_Train --repo-type dataset --local-dir ./data/annotation
```

### Directory Structure After Download

```
data/annotation/
├── merge_infoseek_train_filtered_balance_sample20k_top5_and_evqa_train_sample20k_top5_w_I2T.json
├── final_related_KB_reflectiVA_v2.json
├── oven_id2path.json
├── final_data_v2_kb_sim.json
├── final_data_sentbert_kb_sim.json
├── final_data_v2_question_sim.json
├── KB_sim_42b8eabda30759e781b4b0b4a3842fc2.json
└── KB_sim_5863b7489960bcc4d270c6399b4fe819.json
```

**Note**: The actual image files are not included in this dataset. You need to download OVEN, Infoseek, and EVQA image datasets separately and organize them according to `oven_id2path.json`.

## Citation

If you use this dataset, please cite the Wiki-R1 project:

```bibtex
@misc{wiki_r1_2025,
  title={Wiki-R1: Curriculum Learning with Label Propagation for Knowledge-Intensive VQA},
  author={[Authors]},
  year={2025},
  howpublished={\url{https://github.com/[your-repo]}}
}
```

## License

[Specify your license here]

## Contact

For questions or issues, please open an issue on the GitHub repository or contact [your contact info].
