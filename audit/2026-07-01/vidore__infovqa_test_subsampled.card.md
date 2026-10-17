---
dataset_info:
  features:
  - name: questionId
    dtype: string
  - name: query
    dtype: string
  - name: answer
    dtype: 'null'
  - name: answer_type
    dtype: 'null'
  - name: image
    dtype: image
  - name: image_filename
    dtype: string
  - name: operation/reasoning
    dtype: 'null'
  - name: ocr
    dtype: string
  - name: data_split
    dtype: string
  - name: source
    dtype: string
  splits:
  - name: test
    num_bytes: 277995931
    num_examples: 500
  download_size: 218577138
  dataset_size: 277995931
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
license: mit
task_categories:
- document-question-answering
- visual-document-retrieval
---

## Dataset Description

This is the test set taken from the [InfoVQA dataset](https://www.docvqa.org/datasets/infographicvqa). includes infographics collected from the Internet using the search query “*infographics*”. Questions and answers were manually annotated.
Questions and answers were manually annotated.

Example of data : (see viewer)

### Data Curation
To ensure homogeneity across our benchmarked datasets, we subsampled the original test set to 500 pairs and renamed the different columns.

### Load the dataset 

```python
from datasets import load_dataset
ds = load_dataset("vidore/infovqa_test_subsampled", split="test")
```

### Dataset Structure

Here is an example of a dataset instance structure: 

```xml
features:
  - name: questionId
    dtype: string
  - name: query
    dtype: string
  - name: answer
    dtype: 'null'
  - name: answer_type
    dtype: 'null'
  - name: image
    dtype: image
  - name: image_filename
    dtype: string
  - name: operation/reasoning
    dtype: 'null'
  - name: ocr
    dtype: string
  - name: data_split
    dtype: string
  - name: source
    dtype: string
```

## Citation Information

If you use this dataset in your research, please cite the original dataset as follows:

```latex
    @misc{mathew_infographicvqa_2021,
	title = {{InfographicVQA}},
	copyright = {arXiv.org perpetual, non-exclusive license},
	url = {https://arxiv.org/abs/2104.12756},
	doi = {10.48550/ARXIV.2104.12756},
	urldate = {2024-06-02},
	publisher = {arXiv},
	author = {Mathew, Minesh and Bagal, Viraj and Tito, Rubèn Pérez and Karatzas, Dimosthenis and Valveny, Ernest and Jawahar, C. V},
	year = {2021},
	note = {Version Number: 2},
	keywords = {Computation and Language (cs.CL), FOS: Computer and information sciences, Computer Vision and Pattern Recognition (cs.CV)},
}
```