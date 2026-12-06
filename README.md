# Car-Part Retrieval

Take a photo of a car part. The system tells you **what type of part it is** (oil filter, brake pad, wheel...) or says **"I'm not sure"** when it does not know.

This repo has two jobs side by side:

1. **Research code** for a thesis: experiments that measure how well the idea works.
2. **A small web service** (FastAPI) that shows the idea working, with a demo page.

If you are new, read this file once from top to bottom (10 minutes), then do the "First day" steps.

---

## 1. The idea in plain words

A mechanic holds a worn part and needs the right spare part from the catalogue. Typing the name is slow. A photo is faster.

Think of a very good **shop assistant who has seen thousands of part photos**:

- You show a photo. The assistant says "that looks like an oil filter".
- If the part is something the assistant has never seen, a good assistant says "I don't know, ask the boss" and does not guess. **Saying "I don't know" is a main feature of this project.**

### How the computer does it (no maths)

1. **Embedding.** A model called **CLIP** turns a photo into a list of numbers (a "vector"). Photos of similar things get similar numbers.
2. **Gallery.** We keep the numbers of many known photos, each labelled with its part type. This is the "catalogue".
3. **Search.** For a new photo we find the most similar gallery photos. Their label is the answer.
4. **Refuse when unsure.** If even the best match is not similar enough (below a **threshold**), we answer "I don't know".

```
 photo --> check/clean --> (find the part box) --> CLIP numbers --> compare with gallery --> answer or "not sure"
                     \--> read text on the part (OCR) --> part number / brand --> helps the search
```

---

## 2. Words you will meet

| Word | Meaning in one line |
|---|---|
| **Query** | The photo we ask about. |
| **Gallery / catalogue** | The known, labelled photos we search in. |
| **Type level** | We name the *kind* of part (oil filter), not the exact product number. |
| **Seen / held-out type** | Seen = the model trained on this type. Held-out = never trained on it (a fair test of new types). |
| **Recall@1** | Share of queries where the first answer is right. Higher is better. |
| **Fine-tuning** | Training CLIP a bit more on car parts. It helps on seen types but can hurt on new ones. |
| **Blend (WiSE-FT)** | Mixing the original and the fine-tuned model weights. Keeps most of the gain, loses less on new types. |
| **Abstention** | Answering "I don't know". |
| **FAR (false accept rate)** | Share of *unknown* parts that still get an answer. We aim for 5% or less. |
| **False abstention** | Share of *known* parts we wrongly refuse. This is the price of a low FAR. |
| **YOLO** | A model that finds where the part is in the photo (draws a box). |
| **OCR** | Reading printed text (part numbers, brands) from the photo. |
| **Qdrant** | The database that stores vectors and finds similar ones fast. |
| **Split `type_v2`** | The fixed way the data is divided into train / gallery / queries. Do not change it. |

---

## 3. What is where

Start with these files:

| File or folder | What it is |
|---|---|
| `app/` | The web service: `main.py` (full service), `demo_main.py` (small demo only), `api/` (endpoints). |
| `pipeline/` | The steps for one photo: clean (`preprocessor.py`, `adaptive_preprocessor.py`), find part (`yolo_detector.py`, `query_crop.py`), CLIP (`embedding.py`), read text (`ocr_extractor.py`, `part_number.py`, `brand_matcher.py`), part-type answer (`type_identifier.py`). |
| `search/` | Search and combine results: `qdrant_index.py`, `merger.py`. |
| `configs/` | One YAML file per experiment. Seeds live here, not in code. |
| `scripts/` | Experiment and data scripts (table below). |
| `tests/` | Automatic tests. Run them before you push. |
| `SERVICE.md`, `DEPLOYMENT.md` | Service docs and how it is deployed. |

Not in git (too big or private), created on your machine:

| Folder | What it holds |
|---|---|
| `data/` | Datasets (tracked with DVC, not git). |
| `results/<hash>/` | One folder per experiment run. A run is never overwritten. |
| `checkpoints/` | Trained model files (about 1.2 GB each). |
| `docs/` | Private thesis documents. Kept local on purpose. |

### The scripts you will use most

| Script | What it does |
|---|---|
| `scripts/run_experiment.py` | Runs a retrieval experiment from a config (used for the crop/preprocessing study A1). |
| `scripts/train_embedding.py` | Fine-tunes CLIP (full fine-tune or two-stage). |
| `scripts/wise_ft.py` | Blends original and fine-tuned weights. |
| `scripts/run_a5_seeds.py`, `scripts/eval_a5.py` | A5: how much fine-tuning helps and what it costs on new types, over 3 seeds. |
| `scripts/eval_a6.py` | A6: the "I don't know" experiment (threshold, FAR, false abstention). |
| `scripts/eval_conditions.py` | A4: accuracy under simulated garage conditions (glare, low light, clutter...). |
| `scripts/train_flyp.py` | An extra training method (FLYP) that also uses the part name as text. |
| `scripts/zero_shot_caption.py` | A baseline that uses only the text "a photo of a ..." with no training. |
| `scripts/plot_*.py` | Make the thesis figures from saved results. |
| `scripts/data/` | Collecting, cleaning and splitting data. Read the docstring at the top of each script first. |

---

## 4. First day

### 4.1 Set up the computer (Windows, GPU)

You need Anaconda and an NVIDIA GPU. The project uses a conda environment called `ml`.

```powershell
conda activate ml
.\scripts\setup\setup_env.ps1        # installs torch and paddlepaddle for your CUDA first, then everything else
python scripts\setup\check_env.py    # checks that the GPU is really used
```

**The order matters.** If you only run `pip install -r requirements.txt`, pip may install the slow CPU version of torch without any error, and training becomes about 10 times slower. Always use `setup_env.ps1`. Check your CUDA version with `nvidia-smi`; if it is not 12.6, run for example `.\scripts\setup\setup_env.ps1 -CudaTag cu128`.

`transformers` must stay below version 5 (a newer one breaks the CLIP code). `requirements.txt` already says so.

### 4.2 Run the tests

```powershell
python -m pytest -q
```

All tests should pass (about 200). If one fails on a clean copy, tell the owner before changing anything.

### 4.3 Start the service and see it work

```powershell
$env:ENABLE_OCR='false'; $env:ENABLE_TEXT_SEARCH='false'
python -m uvicorn app.main:app --port 8001
```

Open `http://localhost:8001/demo` and upload a part photo. The first request takes a few seconds (the model loads); later ones are faster.

The small demo-only app (no detector, no OCR, no database) is `app/demo_main.py`; it is what `Dockerfile.demo` runs. **It has no password. Do not put it on the internet.**

---

## 5. Running an experiment

Every number in the thesis must come from a saved run, so that someone can repeat it.

```powershell
# A1: where to crop (config decides everything)
python scripts\run_experiment.py --config configs\a1_type_v2.yaml

# A5: fine-tuning, three seeds (takes hours on a laptop GPU; B about 48 min per seed)
python scripts\run_a5_seeds.py --config configs\a5\a5_type_v2.yaml --tag a5seeds_v2 --winners 0.05,1e-5,1e-3

# A6: "I don't know" for the frozen model
python scripts\eval_a6.py --checkpoint frozen --out D:\path\to\results\a6\A_frozen
```

Rules for runs:

- A run writes to its own new folder. Never delete or overwrite a finished run.
- Use a clean git state when you run something you will report. If git is dirty, the run is marked `-dirty` and cannot be traced to a commit.
- Seeds are fixed (42, 43, 44). Do not pick the seed that looks best.

---

## 6. The data

- **Large data is not in git.** It lives on a separate drive. Scripts expect it at `E:\car_search_data` (set near the top of each script or config). Ask the project owner for a copy or the path.
- If the `E:` drive letter is missing after a restart, the owner's setup uses a drive alias. Ask before changing paths inside scripts.
- **The split is fixed.** `type_v2` is the final split: 60 part types (55 seen, 5 held-out). Do not rebuild or re-split it. Test photos are real photos only; synthetic images are used for training only.
- **Licences matter.** Every source has a licence. Some data may only be used under a permission and must never leave the machine (no cloud, no git). If you are not sure whether a dataset may be used, ask first.

---

## 7. Rules (this repo is public)

**Never commit:**

- passwords, API keys, tokens, `.env` files (use `.env.example` as the template);
- images, datasets, model weights (`*.pt`), checkpoints;
- anything from a restricted data source;
- local paths or personal details in new files.

**Always:**

- run `python -m pytest -q` before you push;
- write numbers into the thesis only from a saved run in `results/`;
- normalise part numbers with the one function in `pipeline/part_number.py`, never by hand;
- ask before changing the split, the thresholds, or the evaluation code (a small change can silently change every result).

If you committed a secret by mistake, tell the owner **immediately**. Deleting it in a later commit does not remove it from history.

---

## 8. Common problems

| Problem | Likely cause and fix |
|---|---|
| Training is very slow | CPU torch was installed. Re-run `setup_env.ps1` and `check_env.py`. |
| `get_image_features` error or CLIP crash | `transformers` 5.x installed. Install a version below 5 (`pip install "transformers>=4.44.2,<5"`). |
| `FileNotFoundError` on an `E:\...` path | The data drive or its alias is missing. Ask the owner. |
| Service says "photo too small" | The check rejects images under 320 x 320 pixels. Use a larger photo. |
| CI does not run on your push | The workflow is set for the `main` branch; the default branch here is `master`. Ask the owner before changing it. |

---

## 9. More to read

- `SERVICE.md`: the service endpoints and settings.
- `DEPLOYMENT.md`: how it is deployed.
- `configs/`: read one YAML file to see what an experiment fixes.
- The thesis documents (aims, protocol, data description) are kept locally by the owner and not in this repo.

**Who to ask:** the project owner. When you ask, say what you ran, what you expected, and paste the exact error.
