---
dataset_info:
  features:
  - name: query
    dtype: string
  - name: image
    dtype: image
  - name: image_filename
    dtype: string
  - name: options
    dtype: string
  - name: answer
    dtype: string
  - name: page
    dtype: string
  - name: model
    dtype: string
  - name: prompt
    dtype: string
  - name: source
    dtype: string
  splits:
  - name: test
    num_bytes: 90440203
    num_examples: 500
  download_size: 77173415
  dataset_size: 90440203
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
- Figures
- multimodal-retrieval
- QA
- Visual QA
pretty_name: Creative Commons Attribution-ShareAlike 4.0 International License
license: cc-by-sa-4.0
size_categories:
- n<1K
---
## Dataset Description

This is a VQA dataset based on figures extracted from arXiv publications taken from ArXiVQA dataset from [Multimodal ArXiV](https://arxiv.org/abs/2403.00231). The questions were generated synthetically using GPT-4 Vision.

### Data Curation
To ensure homogeneity across our benchmarked datasets, we subsampled the original test set to 500 pairs. Furthermore we renamed the different columns for our purpose.

### Load the dataset 

```python
from datasets import load_dataset
ds = load_dataset("vidore/arxivqa_test_subsampled", split="test")
```

### Dataset Structure

Here is an example of a dataset instance: 

```xml
features:
  - name: query
    dtype: string
  - name: image
    dtype: image
  - name: image_filename
    dtype: string
  - name: options
    dtype: string
  - name: answer
    dtype: string
  - name: page
    dtype: string
  - name: model
    dtype: string
  - name: prompt
    dtype: string
  - name: source
    dtype: string
```

## Citation Information

If you use this dataset in your research, please cite the original dataset as follows:

```bibtex
      @misc{li2024multimodal,
            title={Multimodal ArXiv: A Dataset for Improving Scientific Comprehension of Large Vision-Language Models}, 
            author={Lei Li and Yuqi Wang and Runxin Xu and Peiyi Wang and Xiachong Feng and Lingpeng Kong and Qi Liu},
            year={2024},
            eprint={2403.00231},
            archivePrefix={arXiv},
            primaryClass={cs.CV}
        }
```