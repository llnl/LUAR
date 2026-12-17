# Learning Universal Authorship Representations

This is the official repository for the EMNLP 2021 paper ["Learning Universal Authorship Representations"](https://aclanthology.org/2021.emnlp-main.70/). The paper studies whether the authorship representations learned in one domain transfer to another. To do so, we conduct the first large-scale study of cross-domain transfer for authorship verification considering zero-shot transfers involving three disparate domains: Amazon Reviews, fanfiction short stories, and Reddit comments.

## HuggingFace
LUAR model variations are now available on HuggingFace! They can be found [here](https://huggingface.co/collections/rrivera1849/luar-65133328387d403b2e6f33a2).

## Installation

### Windows and PyCharm

Install [64-bit Python 3.9](https://www.python.org/downloads/release/python-3913/) to use the pinned dependencies. The default installation uses CPU builds of PyTorch on Windows. This setup can run preprocessing and a short training check on a machine without an NVIDIA GPU. From the repository root in PowerShell, create a fresh virtual environment.

```powershell
py -3.9 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install 'pip==24.0'
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python .\src\main.py --help
```

In PyCharm, select `.venv\Scripts\python.exe` as the interpreter and set the working directory to the repository root. Start training with `--gpus 0 --precision 32`.

### Optional NVIDIA CUDA 12.8 environment

For training on a CUDA 12.8 compatible NVIDIA GPU, create a separate environment and run the project with `--gpus 1`.

```powershell
py -3.9 -m venv venv\luar-gpu
$gpuPython = '.\venv\luar-gpu\Scripts\python.exe'
& $gpuPython -m pip install 'pip==24.0'
& $gpuPython -m pip install -r requirements-cu128.txt
& $gpuPython -m pip check
& $gpuPython -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

### Linux and macOS

Use Python 3.9 to create the virtual environment and install the default requirements.

```bash
python3.9 -m venv vluar
. ./vluar/bin/activate
python -m pip install 'pip==24.0'
python -m pip install -r requirements.txt
```

## Downloading the Data and Pre-trained Weights

Once you've installed the environment, execute the following commands to download the SBERT pre-trained weights, download and preprocess the data:

### Pre-trained Weights

Follow the instructions [here](https://git-lfs.github.com) to install git lfs.

```bash
./scripts/download_sbert_weights.sh
```

In PowerShell, use Git LFS to download the PyTorch weights and leave the other large model exports as pointers.

```powershell
New-Item -ItemType Directory -Force pretrained_weights | Out-Null
$env:GIT_LFS_SKIP_SMUDGE = '1'
try {
    git clone https://huggingface.co/sentence-transformers/paraphrase-distilroberta-base-v1 pretrained_weights/paraphrase-distilroberta-base-v1
} finally {
    Remove-Item Env:GIT_LFS_SKIP_SMUDGE
}
git -C pretrained_weights/paraphrase-distilroberta-base-v1 lfs pull --include='pytorch_model.bin'
```

### Reddit

Reddit has changed their [Data API terms](https://www.redditinc.com/policies/data-api-terms) to disallow the use of user-data to train machine learning models unless permission is explicitly granted by the original poster. 
As such, we're only providing the comment identifiers of the posts used to train our models:

|               Dataset Name              |                                     Download Link                                     |
|:---------------------------------------:|:-------------------------------------------------------------------------------------:|
| [IUR](https://arxiv.org/abs/1910.04979) | https://cs.jhu.edu/~noa/data/reddit.tar.gz                                            |
| [MUD](https://arxiv.org/abs/2105.07263) | https://drive.google.com/file/d/16YgK62cpe0NC7zBvSF_JxosOozG-wxou/view?usp=drive_link |

### Amazon

The amazon data must be requested from [here](https://nijianmo.github.io/amazon/index.html#files) (the "raw review data" (34gb) dataset). Once the data has been downloaded, place the files under "./data/raw_amazon" and run the following command to pre-process the data:

```bash
./scripts/preprocess_amazon_data.sh
```

### Fanfiction

Download the [PAN20 Authorship Verification dataset](https://zenodo.org/records/3724096). Use the large archive to reproduce the paper and the small archive for an initial run. Extract the archive and place the text and truth JSONL files at `data/pan_paragraph/data.jsonl` and `data/pan_paragraph/truth.jsonl`, respectively.

PAN preprocessing runs on the CPU in both the CPU and CUDA environments. It reads the JSONL files and uses spaCy's rule-based English sentence splitter. `--num_workers` sets the number of CPU worker processes. GPU selection with `--gpus 1` applies to LUAR training and evaluation through `src/main.py`.

```bash
./scripts/preprocess_fanfiction_data.sh
```

In PowerShell, use the Python interpreter created above.

```powershell
& $python .\scripts\preprocess_pan_into_paragraphs.py .\data\pan_paragraph\data.jsonl .\data\pan_paragraph\truth.jsonl --num_workers 2
```

The script writes `train_raw.jsonl`, `queries_raw.jsonl`, and `targets_raw.jsonl` to `data/pan_paragraph/`. Reuse these files for subsequent training and evaluation runs, including after switching between CPU and GPU environments. Rerun preprocessing when the input dataset or preprocessing logic changes, or when the output files need to be regenerated.

Once the SBERT weights are available, run a one-epoch CPU check on 20 authors.

```powershell
& $python .\src\main.py --dataset_name pan_paragraph --do_learn --gpus 0 --precision 32 --num_workers 0 --batch_size 2 --num_epoch 1 --period 1 --sanity 20 --experiment_id pan_cpu_test
```

## Path Configuration
The application paths can be changed by modifying the variables in `file_config.ini`:
- **output_path**: Where the experiment results and model checkpoints will be saved. (Default ./output)
- **data_path**: Where the datasets should be stored. (Default ./data)
- **transformer_path**: Where the pretrained model weights for SBERT should be stored. (Default ./pretrained_weights)

We strongly encourage you to set your own paths.

## Reproducing Results

The commands for reproducing each table of results within the paper are found under "./scripts/reproduce/table_N.sh". 

## Training

The commands to train the SBERT model are shown below. There are two types of training: single domain and multi-domain. In short, single-domain models are trained on one dataset while multi-domain models are trained on two datasets. 

The dataset names available for training are:
* iur_dataset - The Reddit dataset from [here](https://aclanthology.org/D19-1178/).
* raw_all - The Reddit Million User Dataset (MUD).
* raw_amazon - The Amazon Reviews dataset.
* pan_paragraph - The PAN Short Stories dataset.


## Training Single-Domain Models

#### Reddit Comments
```bash
python main.py --dataset_name raw_all --do_learn --validate --gpus 4 --experiment_id reddit_model
```
#### Amazon Reviews
```bash
python main.py --dataset_name raw_amazon --do_learn --validate --experiment_id amazon_model
```
#### Fanfiction Stories
```bash
python main.py --dataset_name pan_paragraph --do_learn --validate --experiment_id fanfic_model
```

## Training Multi-Domain Models

### Reddit Comments + Amazon Reviews
```bash
python main.py --dataset_name raw_all+raw_amazon --do_learn --validate --gpus 4 --experiment_id reddit_amazon_model
```
### Amazon Reviews + Fanfiction Stories
```bash
python main.py --dataset_name raw_amazon+pan_paragraph --do_learn --validate --gpus 4 --experiment_id amazon_stories_model
```
#### Reddit Comments + Fanfiction Stories
```bash
python main.py --dataset_name raw_all+pan_paragraph --do_learn --validate --gpus 4 --experiment_id reddit_stories_model
```

## Evaluating
The commands to evaluate on each dataset is shown below. Replace <experiment_id> with the experiment identifier that was used during training. For example, if you followed the commands for single domain training shown above, valid experiment identifiers would be: reddit_model, amazon_model and fanfic_model. 

### Reddit Comments
```bash
python main.py --dataset_name raw_all --evaluate --experiment_id <experiment_id> --load_checkpoint
```

### Amazon Reviews
```bash
python main.py --dataset_name raw_amazon --evaluate --experiment_id <experiment_id> --load_checkpoint
```

### Fanfiction Stories
```bash
python main.py --dataset_name pan_paragraph --evaluate --experiment_id <experiment_id> --load_checkpoint
```

## Contributing

To contribute to LUAR, just send us a [pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests).
When sending a request, make `main` the destination branch on the LUAR repository.

## Citation

If you use our code base in your work, please consider citing:

```
@inproceedings{uar-emnlp2021,
  author    = {Rafael A. Rivera Soto and Olivia Miano and Juanita Ordonez and Barry Chen and Aleem Khan and Marcus Bishop and Nicholas Andrews},
  title     = {Learning Universal Authorship Representations},
  booktitle = {EMNLP},
  year      = {2021},
}
```

## Contact

For questions about our paper or code, please contact [Rafael A. Rivera Soto](riverasoto1@llnl.gov).

## Acknowledgements

Here's a list of the people who have contributed to this work: 
- [Olivia Miano](https://github.com/omiano)
- [Juanita Ordonez](https://github.com/hot-cheeto)
- Barry Chen
- [Aleem Khan](https://aleemkhan62.github.io/)
- [Nicholas Andrews](https://www.cs.jhu.edu/~noa/)
- Marcus Bishop

## License

LUAR is distributed under the terms of the Apache License (Version 2.0).

All new contributions must be made under the Apache-2.0 licenses.

See LICENSE and NOTICE for details.

SPDX-License-Identifier: Apache-2.0

LLNL-CODE-844702
