---
dataset_info:
  features:
  - name: questionId
    dtype: string
  - name: query
    dtype: string
  - name: question_types
    dtype: 'null'
  - name: image
    dtype: image
  - name: docId
    dtype: int64
  - name: image_filename
    dtype: string
  - name: page
    dtype: string
  - name: answer
    dtype: 'null'
  - name: data_split
    dtype: string
  - name: source
    dtype: string
  splits:
  - name: test
    num_bytes: 292646894
    num_examples: 500
  download_size: 292321841
  dataset_size: 292646894
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
task_categories:
- document-question-answering
- visual-document-retrieval
language:
- en
tags:
- multimodal
- retrieval
- documents
- QA
size_categories:
- n<1K
license: mit
---

## Dataset Description

This is the test set taken from the [DocVQA dataset](https://www.docvqa.org/datasets/docvqa). It includes collected images from the UCSF Industry Documents Library. Questions and answers were manually annotated.

Example of data (see viewer)

### Data Curation
To ensure homogeneity across our benchmarked datasets, we subsampled the original test set to 500 pairs and renamed the different columns.

### Load the dataset 

```python
from datasets import load_dataset
ds = load_dataset("vidore/docvqa_test_subsampled", split="test")
```

### Dataset Structure

Here is an example of a dataset instance structure: 

```json
features:
  - name: questionId
    dtype: string
  - name: query
    dtype: string
  - name: question_types
    dtype: 'null'
  - name: image
    dtype: image
  - name: docId
    dtype: int64
  - name: image_filename
    dtype: string
  - name: page
    dtype: string
  - name: answer
    dtype: 'null'
  - name: data_split
    dtype: string
  - name: source
    dtype: string
```

## Citation Information

If you use this dataset in your research, please cite the original dataset as follows:

```latex
    @article{mathew_docvqa_2020,
	title = {{DocVQA}: {A} {Dataset} for {VQA} on {Document} {Images}},
	copyright = {arXiv.org perpetual, non-exclusive license},
	shorttitle = {{DocVQA}},
	url = {https://arxiv.org/abs/2007.00398},
	doi = {10.48550/ARXIV.2007.00398},
	urldate = {2024-05-17},
	author = {Mathew, Minesh and Karatzas, Dimosthenis and Jawahar, C. V.},
	year = {2020},
	keywords = {FOS: Computer and information sciences, Computer Vision and Pattern Recognition (cs.CV), Information Retrieval (cs.IR)},
}
```