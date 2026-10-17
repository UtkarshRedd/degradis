---
dataset_info:
  features:
  - name: query
    dtype: string
  - name: image_filename
    dtype: string
  - name: generated_by
    dtype: string
  - name: GPT4 caption
    dtype: string
  - name: image
    dtype: image
  - name: source
    dtype: string
  splits:
  - name: test
    num_bytes: 36916696.161572054
    num_examples: 280
  download_size: 23197538
  dataset_size: 36916696.161572054
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
task_categories:
- document-question-answering
- visual-document-retrieval
language:
- fr
- en
tags:
- retrieval
- multimodal
- table retrieval
- visual qa
- qa
size_categories:
- n<1K
license: mit
---

## Dataset Description

TabFQuAD (Table French Question Answering Dataset) is designed to evaluate TableQA models in realistic industry settings. Using a vision language model (GPT4V), we create additional queries to augment the existing human-annotated ones.

### Data Curation
To ensure homogeneity across our benchmarked datasets, we subsampled the original test set to 280 pairs, leaving the rest for training and renaming the different columns.

### Load the dataset 

```python
from datasets import load_dataset
ds = load_dataset("vidore/tabfquad_test_subsampled", split="test")
```

### Dataset Structure

Here is an example of a dataset instance structure: 

```json
features:
  - name: query
    dtype: string
  - name: image_filename
    dtype: string
  - name: generated_by
    dtype: string
  - name: GPT4 caption
    dtype: string
  - name: image
    dtype: image
  - name: source
    dtype: string
```