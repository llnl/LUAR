# Authorship attribution with LUAR

This fork identifies the most likely authors of an English text from a collection of known authors. It compares two ways to incorporate new works. You can update a cosine similarity profile immediately or refit a logistic regression classifier on saved LUAR embeddings. Both methods return up to three candidates. The system assumes the true author is in the collection.

## Project scope

- **Upstream code.** This fork preserves the history of [LLNL/LUAR](https://github.com/LLNL/LUAR/tree/c0320eafb0a7685367ca00c12ecf5015d7e6daf3) through `c0320ea` and the Windows, CUDA and PAN20 setup in `691f870`. It reuses [SelfAttention](src/models/layers.py) directly and follows the [original LUAR architecture](src/models/transformer.py). The [upstream documentation](#learning-universal-authorship-representations) follows this guide.
- **Pretrained model.** The [encoder adapter](attribution/encoder.py) uses [rrivera1849/LUAR-CRUD](https://huggingface.co/rrivera1849/LUAR-CRUD) at revision `27c903cfaaa8d8f8dc40df42b21e3aa96bfdc4ab`. It loads safetensors weights into the existing Transformers version with strict parameter checks. The encoder stays frozen throughout training and evaluation.
- **New contributions.** The [attribution package](attribution/) adds incremental enrollment, persistent embeddings and profiles, a retrainable classifier, a FastAPI service and a reproducible PAN18 benchmark. The repository includes [tests](tests/) and [benchmark results](reports/pan18.csv).

## Run on Windows with PyCharm

Run PowerShell from the repository root. In PyCharm, select `venv\luar-gpu\Scripts\python.exe` as the interpreter and the repository root as the working directory. On a new machine, first follow the [CUDA 12.8 setup](#optional-nvidia-cuda-128-environment). The tested environment uses Python 3.9.13, PyTorch 2.7.1+cu128, Transformers 4.14.1, scikit-learn 1.2.0 and an NVIDIA RTX 5070.

```powershell
$py = '.\venv\luar-gpu\Scripts\python.exe'
& $py -m pip install -r requirements-attribution.txt
& $py -m pip check
& $py -m attribution.download --pan18
& $py -m attribution.encoder
& $py -m uvicorn attribution.api:create_app --factory --host 127.0.0.1 --port 8000
```

The downloader verifies SHA-256 checksums and reuses local files. Omit `--pan18` if you only need the API. The encoder check should print the GPU name, `cuda:0`, a vector shape of `(512,)` and a positive norm. This workflow requires neither PAN20 preprocessing nor training through `src/main.py`.

To launch from PyCharm, run the `uvicorn` module with arguments `attribution.api:create_app --factory --host 127.0.0.1 --port 8000`. Use a single worker for the local collection. The service has no authentication and is intended for local use.

## Enroll authors and compare predictions

Open [FastAPI /docs](http://127.0.0.1:8000/docs) and choose **Try it out**, or send the same requests from Postman.

1. **Upload works** with `POST /authors`. Use multipart form data with a case-sensitive `name` field and one or more `files` fields. Each UTF-8 `.txt` file should contain one complete work of up to 2 MiB. Reuse a name to extend its profile. After whitespace normalization, the API skips duplicates for the same author and returns HTTP 409 for conflicting authors. The response includes `added`, `skipped`, `extraction_s` and `update_s`.
2. **Check the collection** with `GET /authors`. It returns each author's distinct work count and whether the classifier is up to date.
3. **Predict immediately** with `POST /predict` using the JSON body below. The default method is `cosine`.
4. **Train** with `POST /train` once the collection has at least two authors. The server returns HTTP 202 and a job `id`. Poll `GET /jobs/{job_id}` while the status is `running`. The possible final states are `completed`, `failed`, `timed_out` and `stale`. Only one job can run at a time. Job history lasts for the server session.
5. **Compare** after the job completes. Send the same text to `POST /predict` with `method` set to `logistic`. Adding a distinct work updates the cosine profile immediately and makes logistic prediction unavailable (HTTP 409) until the next successful training job. If the collection changes during training, the server discards the stale result.

Example request body for `POST /predict`

```json
{"text": "The rain had stopped by the time we reached the station.", "method": "cosine"}
```

To try both methods in a second PowerShell terminal, replace the example file paths with your own.

```powershell
$api = 'http://127.0.0.1:8000'
curl.exe -F "name=Author A" -F "files=@a1.txt" -F "files=@a2.txt" "$api/authors"
curl.exe -F "name=Author B" -F "files=@b1.txt" -F "files=@b2.txt" "$api/authors"
$query = @{text='The rain had stopped by the time we reached the station.'; method='cosine'}
Invoke-RestMethod "$api/predict" -Method Post -ContentType 'application/json' -Body ($query | ConvertTo-Json)
$job = Invoke-RestMethod "$api/train" -Method Post
do {
    Start-Sleep -Milliseconds 250
    $job = Invoke-RestMethod "$api/jobs/$($job.id)"
} while ($job.status -eq 'running')
$job
if ($job.status -eq 'completed') {
    $query.method = 'logistic'
    Invoke-RestMethod "$api/predict" -Method Post -ContentType 'application/json' -Body ($query | ConvertTo-Json)
}
```

## How the methods work

The [collection](attribution/core.py) uses the same encoder and `Ranker.predict` interface for both methods. Each work is split into consecutive chunks of at most 510 tokens plus two special tokens. The encoder processes up to 16 chunks per batch. Masked mean pooling, self-attention, max pooling and a linear projection produce one 512-dimensional vector per work. The collection applies L2 normalization, so each work contributes one unit vector regardless of length.

- **Cosine similarity** compares the query vector with the normalized mean of each author's work vectors.
- **Logistic regression** fits one example per work across all current authors. Scores are estimated class probabilities. Compare the rankings and accuracy across methods because the scores have different scales.

The service stores names, SHA-256 fingerprints, embeddings and profiles in `output/attribution/works.npz`. It stores class labels, coefficients and intercepts in `output/attribution/logistic.npz`. Each file is replaced atomically. A shared revision identifies compatible profiles and classifier parameters. The collection does not retain raw text. Git ignores `output/`.

The [training job](attribution/jobs.py) passes only embeddings and labels to a separate CPU process. The server stops the process if it exceeds the 3,600-second limit. Retraining reuses all embeddings, so `extraction_s` is zero. The `fit_s` field measures parameter fitting alone. The `total_s` field also includes process startup, data transfer and saving the model.

## Reproduce the PAN18 benchmark

The [PAN18 loader](attribution/pan18.py) reads the [official Zenodo archive](https://zenodo.org/records/3737849) from `data/pan18.zip`. It uses the four English test problems from [PAN18 Cross-Domain Authorship Attribution](https://pan.webis.de/clef18/pan18-web/authorship-attribution.html), with 20, 15, 10 and 5 candidates respectively. Each scenario uses a separate temporary collection. The benchmark leaves the API collection untouched.

```powershell
$py = '.\venv\luar-gpu\Scripts\python.exe'
& $py -m attribution.download --pan18
& $py -m attribution.benchmark --seed 42
```

The resulting `output/pan18.json` records the configuration, archive checksum, selected filenames, newly enrolled authors, duplicates and per-problem results. After the run above, use these commands to reproduce the five-seed summary.

```powershell
foreach ($seed in 43,44,45,46) {
    & $py -m attribution.benchmark --seed $seed --output "output/pan18-$seed.json"
}
& $py -m attribution.report output/pan18.json output/pan18-43.json output/pan18-44.json output/pan18-45.json output/pan18-46.json
```

### Evaluation protocol

- **Split by work before chunking.** Keep the official reference and test sets separate. Remove duplicate references and check for identical text across the split after whitespace normalization within each problem. Sample five distinct works per author and use the first 1, 3 or 5. Both methods see the same test works in every scenario.
- **Simulate new authors.** Enroll 80% of candidates first, then add the remaining 20% as a group of 4, 3, 2 or 1 new authors, depending on the problem. Refit logistic regression from scratch on all available work vectors. For the new-author metrics, select test cases whose true author is new. All candidates still compete for each prediction. Macro-F1 for this subset averages over the new labels only.
- **Average across problems and seeds.** Keep all 209 official test cases, including duplicates recorded in the manifest. The problems reuse texts and cover 78 distinct test works. Give each problem equal weight, then average the runs with equal weight per seed. The runs measure sensitivity to sample selection on the same corpus.
- **Measure enrollment time.** Warm up the GPU and encode each distinct text once per run. Estimate the cost for the entire group of new authors from the first measured extraction time for each new work plus profile updates and storage. For logistic regression, add the full training job time. Exclude initial model loading, HTTP transfer, enrollment of existing authors and test predictions.

### Results on an RTX 5070

The table shows mean scores as percentages for seeds 42–46. Enrollment time is in seconds. The [reference CSV](reports/pan18.csv) contains one row per seed, reference count (`k`) and method, followed by six rows labeled `mean`. Scores in the CSV are fractions. The aggregation command writes a fresh copy to `output/summary.csv`. Timings vary with hardware and system load.

| Works per author | Method | Macro-F1 | Top-1 | Top-3 | New macro-F1 | New top-1 | New top-3 | Enrollment (s) |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Cosine | 29.5 | 38.4 | 62.6 | 35.9 | 33.8 | 61.9 | 0.075 |
| 1 | Logistic | 37.1 | 47.5 | 69.7 | 45.0 | 46.2 | 69.9 | 0.886 |
| 3 | Cosine | 47.5 | 54.9 | 79.1 | 61.0 | 62.1 | 80.7 | 0.219 |
| 3 | Logistic | 46.2 | 57.5 | 78.1 | 58.5 | 61.6 | 73.8 | 1.028 |
| 5 | Cosine | 52.1 | 58.1 | 81.9 | 63.1 | 63.7 | 88.3 | 0.355 |
| 5 | Logistic | 48.9 | 59.7 | 80.9 | 62.3 | 67.0 | 83.8 | 1.160 |

**When is retraining worthwhile?** With one reference per author, logistic regression improved mean top-1 accuracy by 9.1 percentage points and top-3 by 7.1 points. With three or five references, cosine profiles gave higher overall macro-F1 and top-3 accuracy and faster enrollment. Logistic regression still led on overall top-1 by 2.6 and 1.5 points respectively. With three references, that top-1 advantage did not hold for new authors.

Extraction averaged 71, 215 and 351 ms for the three scenarios. Fitting took 7.6, 9.5 and 11.2 ms. The full job added about 0.81 seconds. These results cover equal numbers of reference works per author.

## Run the tests

```powershell
& $py -m unittest discover -s tests -v
$env:LUAR_GPU_TEST = '1'
& $py -m unittest discover -s tests -v
Remove-Item Env:LUAR_GPU_TEST
```

The first run skips the GPU test by default. The second uses the real encoder and 15 PAN18 works to exercise the FastAPI endpoints, compare both methods and reload the saved profiles and classifier from a temporary directory.

---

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
