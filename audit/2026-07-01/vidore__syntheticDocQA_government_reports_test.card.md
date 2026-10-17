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
    num_bytes: 382540990
    num_examples: 1000
  download_size: 338596059
  dataset_size: 382540990
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*
license: mit
language:
- en
size_categories:
- n<1K
task_categories:
- document-question-answering
- visual-document-retrieval
tags:
- multimodal
- retrieval
- Document Retrieval
- administration
- legal
- government reports
---

## Dataset Description
This dataset is part of a topic-specific retrieval benchmark spanning multiple domains, which evaluates retrieval in more realistic industrial applications. 
It includes documents about the **Government Reports** that allow ViDoRe to benchmark administrative/legal documents. 


### Data Collection
Thanks to a crawler (see below), we collected 1,000 PDFs from the Internet with the query ('government reports'). From these documents, we randomly sampled 1000 pages.
We associated these with 100 questions and answers generated using Claude-3 Sonnet, a high-quality proprietary vision-language model.


**Web Crawler**

We implemented a web crawler to efficiently collect large volumes of documents related to a given topic. 
The crawler is seeded with a user-defined query (e.g. "artificial intelligence") and then uses GPT-3.5 Turbo to brainstorm related topics and subtopics. 
This query augmentation strategy aims to broaden and deepen the search. GPT-3.5 Turbo is further used to generate diverse search queries from each subtopic. 
This query set is then consumed by a pool of parallel workers whose job is to fetch the associated most relevant documents. 
We use [SerpAPI](https://serpapi.com/) along with a filetype filter (PDF documents only) to programmatically scrape Google Search rankings. 
Each file is hashed and stored in a Bloom filter shared among workers to avoid duplicate documents in the final corpus. 
Unique scraped files are downloaded and inserted into a SQLite database along with additional metadata.

### Data Curation

As the queries (and answers) are generated using a Vison Language Model, human annotators extensively filtered them for quality and relevance.

### Load the dataset 

```python
from datasets import load_dataset
ds = load_dataset("vidore/syntheticDocQA_government_reports_test", split="test")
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
      author={Manuel Faysse and Hugues Sibille and Tony Wu and Gautier Viaud and Céline Hudelot and Pierre Colombo},
      year={2024},
      eprint={2407.01449},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2407.01449}, 
}
```