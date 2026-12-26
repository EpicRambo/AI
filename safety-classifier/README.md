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

## First results

40 made-up observations, networking disabled, on a 4-core cloud machine with no graphics card:

| Model | Correct | Mean time |
|---|---|---|
| Gemma 4 E2B (Q4) | 37 of 40 | 1.96 s |
| Gemma 4 E4B (Q4) | 39 of 40 | 3.27 s |

**These show that the pipeline works, not how accurate it will be.** The same author wrote the samples, their answers and the placeholder framework, so they are easier than real observations.

## Tests

```bash
python3 -m unittest discover -s tests
```
