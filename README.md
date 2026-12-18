# Authorship attribution with LUAR

This fork ranks up to three likely authors of an English text from a collection of known authors. It compares cosine similarity, standard logistic regression and class-weighted logistic regression on the same frozen LUAR embeddings. The system assumes the true author is in the collection.

## Project scope

- **Upstream code.** This fork preserves the history of [LLNL/LUAR](https://github.com/LLNL/LUAR/tree/c0320eafb0a7685367ca00c12ecf5015d7e6daf3) through `c0320ea` and the Windows, CUDA and PAN20 setup in `691f870`. It reuses [SelfAttention](src/models/layers.py) directly and follows the [original LUAR architecture](src/models/transformer.py). The [upstream documentation](#learning-universal-authorship-representations) follows this guide.
- **Pretrained model.** The [encoder adapter](attribution/encoder.py) uses [rrivera1849/LUAR-CRUD](https://huggingface.co/rrivera1849/LUAR-CRUD) at revision `27c903cfaaa8d8f8dc40df42b21e3aa96bfdc4ab`. It loads safetensors weights into the existing Transformers version with strict parameter checks. The encoder stays frozen throughout training and evaluation.
- **New contributions.** The [attribution package](attribution/) adds incremental enrollment, persistent embeddings and profiles, two retrainable classifiers, a FastAPI service, a PAN18 benchmark and a PAN20 scalability study. The repository includes [tests](tests/) and [benchmark results](reports/).

## Linux quick start for the attribution API

Use a fresh checkout of this fork on **Linux x86_64** with glibc 2.28 or newer, Bash, curl, tar, gzip, sha256sum, getconf and working system CA certificates. Allow about 15 GB of free space for the environment, cache and downloads. Use a local filesystem with hard-link support. Run as your normal user. The first run needs Internet access.

Check that `nvidia-smi` lists the RTX 5090. Use a current NVIDIA driver with CUDA 12.8 support. [NVIDIA lists 570.124.06](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html) for CUDA 12.8 Update 1 on Linux. The script installs [PyTorch 2.7.1 with the CUDA 12.8 runtime](https://pytorch.org/get-started/previous-versions/#v271) for [Blackwell GPUs](https://pytorch.org/blog/pytorch-2-7/). The system driver is a prerequisite. A separate CUDA Toolkit installation is unnecessary.

From the repository root, run one command and leave the terminal open.

```bash
bash scripts/setup_linux.sh
```

1. Wait for `Uvicorn running on http://127.0.0.1:8000`. The terminal prints the detected GPU and the result of a 512-dimensional CUDA embedding check. A fresh installation starts with zero authors and both classifiers unavailable.
2. Import [postman/PAN18.postman_collection.json](postman/PAN18.postman_collection.json) into Postman Desktop. In **Import authors and train**, open **1. Import PAN18 references**. Select `data/pan18.zip` in the required `archive` field under **Body → form-data**. Keep the defaults for 40 English authors across both splits, or choose `split=test` for 20 authors. Send the request and poll **2** until `completed`.
3. Use **3** to list authors. Cosine prediction is available immediately. To enable the two logistic methods, send **4. Train both classifiers**, poll **5** until `completed`, then repeat **3** to verify both readiness flags.
4. Benchmarks work independently of import and training. To evaluate PAN18, send **1A** in **Benchmark PAN18 or PAN20**, poll **2** until `completed`, then send **3** to retrieve the CSV. This takes 16 scenarios. The API also saves the file in `output/benchmarks/`. Requests **1C** and **1D** require [optional PAN20 setup](#optional-pan20-on-linux).

**What setup changes.** [The installer](scripts/setup_linux.sh) verifies a pinned uv download, creates `venv/attribution-linux/` with CPython 3.9 and installs the [locked API dependencies](requirements-linux.txt). It can use an existing Python 3.9 or fetch 3.9.25 under `venv/`. It verifies the LUAR weights and [PAN18 archive](https://zenodo.org/records/3737849) by SHA-256. It skips PAN20 and the original trainer. The [encoder check](attribution/encoder.py) processes a single sample sentence in memory. Setup leaves enrollment and training to the user.

**Restart and recovery.** Stop with **Ctrl+C**. Start again with `venv/attribution-linux/bin/python main.py`. Rerunning setup reuses verified downloads. Startup restores any existing authors and compatible classifiers from `output/attribution/`. For manual test files use `venv/attribution-linux/bin/python -m attribution.manual_testing`.

If installation stops, check the reported file or driver, free space and port 8000. Downloads require access to GitHub releases, PyPI, PyTorch, Hugging Face and Zenodo. The API binds to loopback and has no authentication. Keep this demo local because [Python 3.9 has reached end of life](https://devguide.python.org/versions/).

To run the full test suite including CUDA in a separate terminal, use `LUAR_GPU_TEST=1 venv/attribution-linux/bin/python -m unittest discover -s tests`. The tests use temporary collections.

### Optional PAN20 on Linux

Only the PAN20 scalability benchmark needs these files. In another terminal, run **one** of the following commands from the repository root.

```bash
# Download the 4.4 GB large training ZIP and extract it. Allow 17 GB free.
bash scripts/setup_pan20.sh

# Alternatively, supply the original local ZIP. Allow 13 GB free for extraction.
bash scripts/setup_pan20.sh /path/to/pan20-authorship-verification-training-large.zip
```

The [optional installer](scripts/setup_pan20.py) reads the [official large training set](https://zenodo.org/records/3724096), verifies both JSONL files by SHA-256 and keeps only `data/pan_paragraph/data.jsonl` and `truth.jsonl` from the download. It preserves a user-supplied ZIP and refuses to replace conflicting files. Once it prints `PAN20 is ready`, send **1D** for a 50-author check. The running API sees the files immediately. No preprocessing or restart is required.

## Run on Windows with PyCharm

Run PowerShell from the repository root. In PyCharm, select `venv\luar-gpu\Scripts\python.exe` as the interpreter and the repository root as the working directory. On a new machine, first follow the [CUDA 12.8 setup](#optional-nvidia-cuda-128-environment). The tested environment uses Python 3.9.13, PyTorch 2.7.1+cu128, Transformers 4.14.1, scikit-learn 1.2.0 and an NVIDIA RTX 5070.

```powershell
$py = '.\venv\luar-gpu\Scripts\python.exe'
& $py -m pip install -r requirements-attribution.txt
& $py -m pip check
& $py -m attribution.download --pan18
& $py -m attribution.encoder
```

The downloader verifies SHA-256 checksums and reuses local files. Include `--pan18` to get `data/pan18.zip` for the benchmark, upload and manual tests. The encoder check should print the GPU name, `cuda:0`, a vector shape of `(512,)` and a positive norm. This workflow requires neither PAN20 preprocessing nor training through `src/main.py`.

### Start the local API

In PyCharm, open [main.py](main.py) in the repository root and select **Run 'main'**. Leave the script parameters empty. From PowerShell, run the same file with the project interpreter.

```powershell
.\venv\luar-gpu\Scripts\python.exe .\main.py
```

With the GPU environment activated, `python main.py` also works. The launcher accepts no command-line arguments. It starts Uvicorn on `127.0.0.1:8000` with one worker, automatic reload disabled and `info` logging. Open [Swagger UI](http://127.0.0.1:8000/docs) to test the API. The service is local and has no authentication. Stop it with **Ctrl+C** in the terminal or **Stop** in PyCharm before starting another instance on port 8000.

Startup loads LUAR-CRUD on CUDA and restores the local profiles and compatible classifiers from `output/attribution/`. Paths are relative to the repository root even when launched from another directory. Imports, training and benchmarks run only on request. The original [src/main.py](src/main.py) remains the entry point for LUAR training and evaluation.

## Enroll authors and compare predictions

Open [FastAPI /docs](http://127.0.0.1:8000/docs) and choose **Try it out**, or send the same requests from Postman.

1. **Upload works** with `POST /authors`. Use multipart form data with a case-sensitive `name` field and one or more `files` fields. Each UTF-8 `.txt` file should contain one complete work of up to 2 MiB. Reuse a name to extend its profile. After whitespace normalization, the API skips duplicates for the same author and returns HTTP 409 for conflicting authors. The response includes `added`, `skipped`, `extraction_s` and `update_s`.
2. **Check the collection** with `GET /authors`. It returns each author's distinct work count, `classifier_ready` for standard regression and `balanced_ready` for weighted regression.
3. **Predict immediately** with `POST /predict` using the JSON body below. The default method is `cosine`.
4. **Train** with `POST /train` once the collection has at least two authors. The server returns HTTP 202 and a job `id`. Poll `GET /jobs/{job_id}` while the status is `running`. The possible final states are `completed`, `failed`, `timed_out` and `stale`. Only one job can run at a time. Job history lasts for the server session.
5. **Compare** after the job completes. A single job fits both classifiers. Send the same text to `POST /predict` with `method` set to `cosine`, `logistic` and `logistic_balanced` in turn. Adding a distinct work updates the cosine profile immediately and invalidates both classifiers (HTTP 409) until the next successful training job. If the collection changes during training, the server discards both stale fits.

**Upgrading an existing collection.** Restart the API to load the updated code. A compatible older `logistic.npz` still supports standard prediction. Run `POST /train` once to enable `logistic_balanced` without uploading the works again.

Example request body for `POST /predict`

```json
{"text": "The rain had stopped by the time we reached the station.", "method": "cosine"}
```

To try all three methods in a second PowerShell terminal, replace the example file paths with your own.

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
    foreach ($method in 'logistic','logistic_balanced') {
        $query.method = $method
        Invoke-RestMethod "$api/predict" -Method Post -ContentType 'application/json' -Body ($query | ConvertTo-Json)
    }
}
```

## Run benchmarks and PAN18 imports in Postman

Import the [PAN18 and PAN20 Postman collection](postman/PAN18.postman_collection.json) and set `baseUrl` to `http://127.0.0.1:8000`. Restart the API after updating the code. In **Benchmark PAN18 or PAN20**, send one start request (1A–1D), poll **2. Check benchmark status** until `completed`, then send **3. Download CSV report**. The collection saves the job ID from HTTP 202. Training, import and benchmarking share a single job slot. Starting another job while one is running returns HTTP 409.

### Generate a benchmark CSV

Send `POST /benchmark` with **Body → raw → JSON**. The API requires `dataset` and `protocol` in every request. PAN20 also requires `sizes`. A missing body, missing required fields, unsupported options or extra fields return HTTP 422.

Both datasets accept `uniform`, `unequal` and `both`. Use `both` for a single report comparing the two protocols on one shared sample, even without explicit seeds.

| Dataset | Required protocol | Sizes | Local input |
|---|---|---|---|
| `pan18` | `uniform` runs 1, 3 and 5 works per author. `unequal` runs the four scenarios in the [PAN18 comparison](#unequal-reference-counts-on-an-rtx-5070). `both` runs six distinct scenarios, counting the shared three-work control once. | Omit this field. PAN18 defines four candidate pools. | `data/pan18.zip` |
| `pan20` | `uniform` uses three references each. `unequal` uses the rotating counts 1–5 (`mixed_1_5`). `both` compares these on the same queries. | Supply a nonempty array of distinct positive multiples of five. | `data/pan_paragraph/data.jsonl` and `truth.jsonl` |

**Sampling.** Omit `seeds` to draw one fresh sample without a fixed seed. The job then shows `"seeds": null` and the CSV sample rows have an empty `seed` cell. To reproduce an experiment, provide 1–10 distinct integers in `seeds`, including zero if desired. An empty list or explicit `null` is invalid. The API rejects `seed`, `seed_count` and `repeats`. Each sample is shared by the three methods.

For a random PAN18 comparison, keep the official test cases and resample the reference selection, newcomers and any rotating count assignments. The six scenarios across four problems give 24 evaluations.

```json
{"dataset": "pan18", "protocol": "both"}
```

To reproduce the archived PAN18 comparison, supply the five original seeds.

```json
{"dataset": "pan18", "protocol": "unequal", "seeds": [42, 43, 44, 45, 46]}
```

For a random PAN20 sample of 50 authors, the service chooses authors, references and held-out queries from the local pairs.

```json
{"dataset": "pan20", "protocol": "uniform", "sizes": [50]}
```

To reproduce the PAN20 scalability report, request both scenarios and the original seed.

```json
{"dataset": "pan20", "protocol": "both", "sizes": [50, 100, 500, 1000], "seeds": [42]}
```

PAN20 indexes the local files once per job. It reuses matching CLI embeddings from `output/pan20/embeddings.npz` and encodes missing excerpts. A new random sample can therefore take longer. The job reports `stage`, `current_seed`, `processed` and `pending_at_start` during encoding. If a requested size cannot be filled, the API reports a failed job with the eligible count. Both datasets use temporary collections and leave saved authors and classifiers untouched.

Job status includes `completed_scenarios` and `total_scenarios`. A completed job returns `generated_at` (local time with UTC offset), `report_path` and `report_url`. Use **Send and Download** on `GET /jobs/{job_id}/report` for a copy. Keep using the job ID in this URL.

The API names each CSV when it finishes writing the report, using the server's local date, time and UTC offset. For example, `output/benchmarks/2026-12-17_20-43-13+0200-pan18-unequal.csv` was generated at 20:43:13 on 17 December 2026 in UTC+02:00. If the same protocol produces a second file in that second, the filename also includes microseconds. After a restart, open saved CSVs on disk because job IDs expire. See the [CSV column guide](reports/README.md) for definitions and a worked example.

### Import the archive into the active collection

For `POST /pan18/import`, choose **Body → form-data** and select `data/pan18.zip` in the required `archive` file field. Omitting the file returns HTTP 422. With just the file, the API adds all English reference works from both splits.

| Key | Type | Default | Options |
|---|---|---|---|
| `archive` | File | Required | Upload the original outer ZIP from [Zenodo 3737849](https://zenodo.org/records/3737849), up to 16 MiB. The server checks its SHA-256 and reads it in memory. |
| `language` | Text | `en` | `en`, `fr`, `it`, `pl`, `sp` or `all` |
| `split` | Text | `all` | `test`, `train` or `all`. These select the inner archives. Each contains known and unknown texts. |
| `include_unknown` | Text | `false` | Set to `true` only for a full import using the published ground truth. |

**Keep `include_unknown=false` for manual evaluation.** Enrolling unknown texts makes them part of the profiles and future training data. Repeating the import with `false` does not remove previously enrolled texts. The independent benchmark still uses the official split.

| Scope | Authors | Distinct references | Additional unknown texts |
|---|---:|---:|---:|
| English test split | 20 | 139 | 78 |
| English training split | 20 | 140 | 103 |
| Both English splits | 40 | 279 | 181 |
| All languages and splits | 200 | 1,399 | 974 |

The importer identifies repeated authors across problems by their complete sets of reference fingerprints within each language and split. New labels include the split and language, for example `pan18:test:en:candidate00008`. An unambiguous match to an existing profile keeps its local name. The completed job's `aliases` map resolves each original problem label to the name used by the API. For example, `test/en/problem00004/candidate00001` and `test/en/problem00001/candidate00008` identify the same author.

The import extends the persistent collection in one update. It skips existing works, rejects ambiguous assignments and leaves the collection unchanged on failure. During encoding, follow `processed` and `pending_at_start` in the job status. On completion, inspect `added`, `skipped`, `total_authors` and `total_works`, then confirm with `GET /authors`. Cosine prediction is ready immediately. Run `POST /train` after adding works to enable both classifiers. A repeated import that adds nothing preserves both models.

### Prepare files for manual tests

Run the exporter from the repository root. It uses `data/pan18.zip` by default. To use another location, pass the path to the official ZIP as the first argument.

```powershell
.\venv\luar-gpu\Scripts\python.exe -m attribution.manual_testing
```

In Git Bash, run [`bash scripts/prepare_pan18.sh`](scripts/prepare_pan18.sh). Both commands use the same exporter. It works offline without starting the API and leaves the active collection untouched.

The exporter creates `data/manual-testing/pan18/` with all 200 authors across five languages and both splits. It groups duplicate candidates using the same rules as the importer. Running it again restores missing files, skips identical files and stops before overwriting a modified file. Git ignores the generated data.

```text
data/manual-testing/pan18/
  pan18-test-en-candidate00008/
    train/known00001.txt
    test/problem00001-unknown00064.txt
```

The author folder encodes the archive split, language and candidate. Replace hyphens with colons for the default imported label, for example `pan18:test:en:candidate00008`. Check the import job's `aliases` if you already enrolled authors manually. The two subfolders describe the role of each work in either archive split.

- Use `train/` for `POST /authors` when enrolling manually. It contains the known works.
- Use `test/` for `POST /predict`. Each file is assigned to its true author using the official ground truth. The filename includes the first problem where that text appeared.

To paste a test file into Postman as **Body → raw → JSON**, copy a complete request with PowerShell. Change only `method` to compare predictions on the same text.

```powershell
$file = '.\data\manual-testing\pan18\pan18-test-en-candidate00008\test\problem00001-unknown00064.txt'
@{ text = Get-Content -LiteralPath $file -Raw -Encoding UTF8; method = 'cosine' } | ConvertTo-Json | Set-Clipboard
```

## How the methods work

The [collection](attribution/core.py) uses the same encoder and `Ranker.predict` interface for all three methods. Each work is split into consecutive chunks of at most 510 tokens plus two special tokens. The encoder processes up to 16 chunks per batch. Masked mean pooling, self-attention, max pooling and a linear projection produce one 512-dimensional vector per work. The collection applies L2 normalization, so each work contributes one unit vector regardless of length.

- **Cosine similarity** compares the query vector with the normalized mean of each author's work vectors.
- **Standard logistic regression** gives every work equal weight. Authors with more works contribute more training examples.
- **Balanced logistic regression** uses `class_weight="balanced"`. Each work by author *i* receives weight `N / (C × n_i)`, where N is the total number of works, C is the number of authors and n_i is that author's work count. Each author therefore has the same total training weight. With equal counts all weights are one.

The classifiers return probabilities under their respective training weights. Compare rankings and accuracy across methods. A weighted probability and a cosine similarity have different interpretations.

The service stores names, SHA-256 fingerprints, embeddings and profiles in `output/attribution/works.npz`. It stores shared class labels and both sets of coefficients and intercepts in `output/attribution/logistic.npz`. Each file is replaced atomically. A shared revision identifies compatible profiles and classifier parameters. The collection does not retain raw text. Git ignores `output/`.

The [training job](attribution/jobs.py) passes only embeddings and labels to a separate CPU process. The server stops the process if it exceeds the 3,600-second limit. Retraining reuses all embeddings, so `extraction_s` is zero. Job status reports `fit_by_method_s` for each classifier, their sum in `fit_s`, and wall time in `total_s` including process startup, transfer and persistence.

## Reproduce the PAN18 benchmark

The [PAN18 loader](attribution/pan18.py) reads the [official Zenodo archive](https://zenodo.org/records/3737849) from `data/pan18.zip`. It uses the four English test problems from [PAN18 Cross-Domain Authorship Attribution](https://pan.webis.de/clef18/pan18-web/authorship-attribution.html), with 20, 15, 10 and 5 candidates respectively. Each scenario uses a separate temporary collection. The benchmark leaves the API collection untouched.

```powershell
$py = '.\venv\luar-gpu\Scripts\python.exe'
& $py -m attribution.download --pan18
& $py -m attribution.benchmark --protocol unequal --seed 42
```

The CLI requires `--protocol`. Omit `--seed` for one random draw saved in a timestamped JSON file. The command above produces `output/pan18-unequal-42.json` with the archive checksum, ordered reference filenames, the count used for each author, newcomers, duplicate files, timings and per-test rankings. Use the first indicated number of files from each author's list. To reproduce the five-seed comparison, run the remaining seeds and aggregate the reports.

```powershell
foreach ($seed in 43..46) {
    & $py -m attribution.benchmark --protocol unequal --seed $seed
}
$inputs = 42..46 | ForEach-Object { "output/pan18-unequal-$_.json" }
& $py -m attribution.report @inputs --output output/summary-unequal.csv
```

### Evaluation protocol

- **Split by work before chunking.** Keep the official reference and test sets separate. Remove duplicate references and check for identical text across the split after whitespace normalization within each problem. Sample five distinct works per author, then take a prefix for each scenario. All methods use the same references per scenario and the same test works throughout.
- **Simulate new authors.** Enroll 80% of candidates first, then add the remaining 20% as a group of 4, 3, 2 or 1 new authors, depending on the problem. Refit logistic regression from scratch on all available work vectors. For the new-author metrics, select test cases whose true author is new. All candidates still compete for each prediction. Macro-F1 for this subset averages over the new labels only.
- **Average across problems and seeds.** Keep all 209 official test cases, including duplicates recorded in the manifest. The problems reuse texts and cover 78 distinct test works. Give each problem equal weight, then average the runs with equal weight per seed. The runs measure sensitivity to sample selection on the same corpus.
- **Measure enrollment time.** Warm up the GPU and encode each distinct text once per run. Estimate the cost for the entire group of new authors from the first measured extraction time for each new work plus profile updates and storage. Both classifiers become available together. Their CSV rows show individual `fit_s` values and the same shared `job_s` and `add_s`. Exclude initial model loading, HTTP transfer, enrollment of existing authors and test predictions.

### Unequal reference counts on an RTX 5070

The [three-method report](reports/pan18-unequal.csv) covers four scenarios. For the two rotating scenarios, counts repeat in groups of five sorted candidate IDs and shift by one position per seed. Across seeds 42–46 each author receives the extra work exactly once and each mixed count exactly once. Assignment does not use test labels.

| Scenario | Works per author | Cosine top-1 | Standard top-1 | Balanced top-1 |
|---|---|---:|---:|---:|
| `3` | Three each, control | 54.9% | 57.5% | 57.5% |
| `extra_4` | Rotating 4, 3, 3, 3, 3 | 55.2% | 23.6% | 58.1% |
| `mixed_1_5` | Rotating 1, 2, 3, 4, 5 | 53.3% | 23.1% | 57.0% |
| `new_1_old_5` | One per newcomer, five per existing author | 50.6% | 48.2% | 56.1% |

The mixed scenario uses the same total number of reference works as the control. Balanced regression led on average top-1 in all three unequal scenarios, although performance varied across problems and seeds. In the last scenario, top-1 on new authors alone was **42.8% balanced, 14.7% cosine and 0% standard**. With the milder 4/3 imbalance, cosine still led on overall macro-F1 (49.2% vs. 46.9% balanced) and top-3 (80.0% vs. 79.0%).

**Five-author example.** For seed 42, `problem00004` and `extra_4`, author `candidate00001` has four works and the others have three each. On the 16 held-out texts, cosine identified 7 authors correctly, standard regression identified 4 and balanced regression identified 10. The [Postman comparison](reports/pan18-postman.csv) lists the top prediction, its score and the true author's rank for each request. A rank of `>3` means the author was absent from the returned list.

### Original uniform baseline

The [original two-method report](reports/pan18.csv) and table below preserve the baseline from commit `691169e`. Scores are percentages averaged over seeds 42–46. Its timings include a single classifier per job. To run all three methods with 1, 3 and 5 works per author, use `--protocol uniform` and aggregate the corresponding `output/pan18-uniform-<seed>.json` files separately. The two classifiers give identical rankings with equal counts.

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

## Reproduce the PAN20 scalability benchmark

The [scalability benchmark](attribution/scalability.py) turns local PAN20 authorship verification pairs into a closed-set attribution experiment. It uses the original `data/pan_paragraph/data.jsonl` and `truth.jsonl` files from the large training set. Skip the paragraph preprocessing step for this experiment. Run from the repository root with the same LUAR checkpoint as the API.

```powershell
.\venv\luar-gpu\Scripts\python.exe -m attribution.scalability --protocol both --sizes 50 100 500 1000 --seed 42
```

For a smaller run, pass `--sizes 50 100`. The command accepts positive multiples of five and skips sizes with too few eligible authors. Use `--data` for another input folder or `--output` to select a separate report and cache directory. It leaves the API collection untouched.

The CLI requires `--protocol uniform`, `--protocol unequal` or `--protocol both` and explicit `--sizes`. Omit `--seed` for fresh sampling. The same explicit seed and input files reproduce the order of authors and excerpts, including the reference and test split. The API accepts a list of seeds in a single request. The CLI runs one sample per invocation.

### Sampling and interpretation

1. The [loader](attribution/pan20.py) validates paired rows and indexes byte offsets across the full corpus. It shuffles candidates and excerpts deterministically before selecting authors. Larger pools retain every smaller pool's authors, texts and assignments.
2. Each eligible author has five candidate references and two held-out queries. Normalized duplicate texts are excluded globally. Within each author the selector rejects excerpts sharing any sequence of ten consecutive lowercased whitespace-separated words. It reserves entire fandoms for testing before LUAR chunking. PAN20 has no original story IDs, so these checks reduce overlap without guaranteeing independent works. The sample favors authors with enough material across fandoms.
3. In `uniform`, everyone has three references. In `mixed_1_5`, successive groups of five authors receive one through five references. Both scenarios use three references per author on average and identical tests. All three methods rank the same candidates for each query. The `fixed_top1` column also follows the smallest pool's queries as the number of competing candidates grows.
4. LUAR encodes each required excerpt once, using all chunks and PyTorch's `high` float32 matrix multiplication setting. Every 250 excerpts and at completion, it saves normalized embeddings and first extraction times to `output/pan20/embeddings.npz`. Subsequent runs reuse matching vectors. For each size and scenario, one job fits both CPU classifiers from scratch in a temporary collection. The command above executes eight jobs and produces 24 method rows.

The timestamped CSV in `output/pan20/` contains the [per-method results](reports/README.md#pan20-scalability). Its companion JSON records the ordered author sample, source lines, pair sides, fandoms, fingerprints, individual job timings and top-three rankings. The rankings follow manifest order, with two queries per author. These are custom attribution results and use a different task from official PAN20 verification.

### PAN20 results at seed 42

The [24-row CSV](reports/pan20-scalability.csv) includes macro-F1, top-1 and top-3 accuracy, extraction time and classifier timings. The table shows top-1 accuracy and the measured duration of one shared retraining job on an AMD Ryzen 5 5600X. The job starts a CPU process, fits both classifiers with one BLAS thread and persists them. Cosine needs no retraining.

| Authors | References per author | Cosine | Standard | Balanced | Shared job |
|---:|:---|---:|---:|---:|---:|
| 50 | 3 | 69.00% | 64.00% | 64.00% | 0.87 s |
| 100 | 3 | 63.00% | 52.00% | 52.00% | 0.95 s |
| 500 | 3 | 53.90% | 39.10% | 39.10% | 2.63 s |
| 1,000 | 3 | 47.00% | 31.35% | 31.35% | 6.31 s |
| 50 | 1–5 | 65.00% | 18.00% | 59.00% | 0.87 s |
| 100 | 1–5 | 61.00% | 16.50% | 48.50% | 1.05 s |
| 500 | 1–5 | 50.10% | 12.90% | 35.00% | 2.97 s |
| 1,000 | 1–5 | 43.15% | 10.20% | 27.55% | 7.77 s |

Cosine led overall in all eight comparisons. On the same first 100 queries with uniform references, cosine top-1 fell from 69% to 50% as the pool grew from 50 to 1,000. The two classifiers fell from 64% to 26%.

**When might retraining help?** For the 1,000-author mixed scenario, balanced regression correctly identified 119 of the 400 queries by authors with only one reference (29.75%). Cosine identified 77 (19.25%) and standard regression identified none. Standard regression chose an author with five references on 1,998 of 2,000 queries. Weighting helped the least represented authors, while cosine gave the highest accuracy across the full pool. See the [breakdown by reference count](reports/README.md#accuracy-by-reference-count).

## Run the tests

```powershell
& $py -m unittest discover -s tests -v
$env:LUAR_GPU_TEST = '1'
& $py -m unittest discover -s tests -v
Remove-Item Env:LUAR_GPU_TEST
```

The first run skips the GPU test by default. The second uses the real encoder and 16 PAN18 works to exercise the FastAPI endpoints, compare all three methods and reload the saved profiles and classifiers from a temporary directory.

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
python src/main.py --dataset_name raw_all --do_learn --validate --gpus 4 --experiment_id reddit_model
```
#### Amazon Reviews
```bash
python src/main.py --dataset_name raw_amazon --do_learn --validate --experiment_id amazon_model
```
#### Fanfiction Stories
```bash
python src/main.py --dataset_name pan_paragraph --do_learn --validate --experiment_id fanfic_model
```

## Training Multi-Domain Models

### Reddit Comments + Amazon Reviews
```bash
python src/main.py --dataset_name raw_all+raw_amazon --do_learn --validate --gpus 4 --experiment_id reddit_amazon_model
```
### Amazon Reviews + Fanfiction Stories
```bash
python src/main.py --dataset_name raw_amazon+pan_paragraph --do_learn --validate --gpus 4 --experiment_id amazon_stories_model
```
#### Reddit Comments + Fanfiction Stories
```bash
python src/main.py --dataset_name raw_all+pan_paragraph --do_learn --validate --gpus 4 --experiment_id reddit_stories_model
```

## Evaluating
The commands to evaluate on each dataset is shown below. Replace <experiment_id> with the experiment identifier that was used during training. For example, if you followed the commands for single domain training shown above, valid experiment identifiers would be: reddit_model, amazon_model and fanfic_model. 

### Reddit Comments
```bash
python src/main.py --dataset_name raw_all --evaluate --experiment_id <experiment_id> --load_checkpoint
```

### Amazon Reviews
```bash
python src/main.py --dataset_name raw_amazon --evaluate --experiment_id <experiment_id> --load_checkpoint
```

### Fanfiction Stories
```bash
python src/main.py --dataset_name pan_paragraph --evaluate --experiment_id <experiment_id> --load_checkpoint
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
