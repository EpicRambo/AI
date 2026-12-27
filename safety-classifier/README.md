# Offline safety observation classifier

Reads safety observations from a CSV, asks an open-weight AI model running on the same computer for the primary hazard category, and writes a CSV with the category, a justification and the processing time. It makes no external API calls and needs no internet once the model is installed.

> This repository is public. Keep real observations, the client's framework, expected answers and results out of it. The `data/` and `results/` folders are ignored by git for that purpose.

## How it works

```
observations.csv ──> classify.py ──> Ollama on 127.0.0.1 ──> open-weight model
framework.csv    ──>      │
                          └──> results.csv + results.run.json
results.csv + expected.csv ──> evaluate.py ──> report.md + comparison.csv
```

- **Python standard library only.** Nothing to install with pip.
- **Fixed answers.** The model can only return a category from the framework, or "Insufficient Information".
- **Local only.** It refuses any address except this computer, ignores system proxies and rejects Ollama cloud models.
- **Blind testing.** `classify.py` ignores any expected-answer column. Scoring is a separate program.
- **Safe to interrupt.** Each result is saved at once. Run the same command again to continue or to retry failures. It will not mix results from two models, prompts or frameworks in one file.

## Set up (Debian or Ubuntu)

1. Install [Ollama](https://docs.ollama.com/linux) and Python 3.11 or newer.
2. Turn off Ollama's cloud features. Run `sudo systemctl edit ollama`, add the lines below, then run `sudo systemctl restart ollama`.

   ```ini
   [Service]
   Environment="OLLAMA_NO_CLOUD=1"
   ```

3. While still online, download a model: `ollama pull gemma4:e4b`.
4. Stop anything else that is using the graphics card, then disconnect from the internet if you want to prove the run is offline.

## Use

```bash
# Try it on the made-up samples
python3 classify.py samples/observations.csv results/sample.csv --model gemma4:e4b
python3 evaluate.py results/sample.csv samples/expected.csv --watts 200 --price-per-kwh 0.25

# Real data, kept in the ignored data/ folder
python3 classify.py data/dev-100.csv results/dev.csv --model gemma4:e4b --framework data/framework.csv
```

The 200 W and 0.25 above are placeholders. Use a plug-in power meter reading and your own tariff.

| Option | Purpose |
|---|---|
| `--limit 10` | Start small: classify only the first 10 |
| `--examples data/dev-100.csv` | Show the model already classified observations. An observation is never shown its own answer |
| `--think` | Let the model reason at length first. Slower |
| `--context 16384` | Needed if a long framework or many examples do not fit in 8,192 tokens |

Input needs an `Observation ID` and an `Observation` column. The framework needs `Category` and `Definition`. `evaluate.py` writes a comparison CSV with an empty "Cause of error" column for reviewing each mistake by hand.

## Compare models unattended

`overnight.py` tests several models on the same observations, carries on if one fails, and writes `summary.md` and `mistakes.csv`. It starts its own private Ollama on port 11435, so no system service changes. It needs no pip packages.

```bash
# 1. Download the models. Safe while other programs use the graphics card. Needs about 20 GB of disk.
python3 overnight.py samples/hard-observations.csv samples/hard-expected.csv results/overnight \
    --model-dir ~/classifier-models --pull-only

# 2. Test them. This unloads the llama.cpp model on port 8080 and loads the same one again at the end.
nohup python3 overnight.py samples/hard-observations.csv samples/hard-expected.csv results/overnight \
    --model-dir ~/classifier-models --hours 7 \
    --pause "python3 llama_server.py pause results/loaded.json" \
    --resume "python3 llama_server.py resume results/loaded.json" \
    > overnight.log 2>&1 &

# 3. Check on it, or stop it early. Stopping also restores the model.
tail overnight.log
pkill -TERM -f overnight.py
```

`llama_server.py` works only when llama.cpp runs in router mode. If it does not, the test stops before unloading anything. A program that asks llama.cpp for a model during the test makes it load again and compete for the graphics card, so pause such programs first. A power cut or `kill -9` skips the restore step.

Add `+think` to a model name in `--configs` to test it with thinking on.

## Sample observations

All samples are invented, so scores on them do not predict accuracy on real observations.

- `samples/observations.csv`: 120 mostly clear reports. Too easy to separate good models.
- `samples/hard-observations.csv`: 58 reports with several hazards, too little detail, misspellings, other languages or misleading instructions.

Results on the 58 hard reports, on a 4-core cloud machine with no graphics card:

| Model | Thinking | Correct | Mean time |
|---|---|---|---|
| Gemma 4 E4B | On | 56 | 33 s |
| Gemma 4 12B | Off | 56 | 41 s |
| Gemma 4 E4B | Off | 49 | 4 s |
| Qwen 3 8B | Off | 46 | 13 s |

The instructions were tuned on Gemma 4 E4B using half of these reports, which may favour it.

## Tests

```bash
python3 -m unittest discover -s tests
```
