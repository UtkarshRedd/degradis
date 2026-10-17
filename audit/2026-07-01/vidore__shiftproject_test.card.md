---
dataset_info:
  features:
  - name: query
    dtype: string
  - name: image
    dtype: image
  - name: image_filename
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
    num_bytes: 429379568
    num_examples: 1000
  download_size: 397960570
  dataset_size: 429379568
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
tags:
- environment
- document retrieval
- visualqa
- qa
size_categories:
- n<1K
license: mit
---
## Dataset Description
This dataset is part of a topic-specific retrieval benchmark spanning multiple domains, which evaluates retrieval in more realistic industrial applications. 
It includes French documents from the [Shift Project](https://theshiftproject.org/) about the **environment**. 
Having a dataset in French allows *ViDoRe* to evaluate the multilingual ability of a retrieval model.


### Data Collection
We collected 5 large documents from the Shift Project reports, totalling 1,000 document pages per topic. We associated these with 100 questions and answers generated using Claude-3 Sonnet, a high-quality proprietary vision-language model.

### Data Curation

As the queries (and answers) are generated using a Vison Language Model, human annotators extensively filtered them for quality and relevance.

### Load the dataset 

```python
from datasets import load_dataset
ds = load_dataset("vidore/shiftproject_test", split="test")
```

### Dataset Structure

Here is an example of a dataset instance structure: 

```json
features:
  - name: query
    dtype: string
  - name: image
    dtype: image
  - name: image_filename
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

```latex
@misc{faysse2024colpaliefficientdocumentretrieval,
      title={ColPali: Efficient Document Retrieval with Vision Language Models}, 
      author={Manuel Faysse and Hugues Sibille and Tony Wu and Bilel Omrani and Gautier Viaud and Céline Hudelot and Pierre Colombo},
      year={2024},
      eprint={2407.01449},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2407.01449}, 
}
```