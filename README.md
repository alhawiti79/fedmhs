# FedMHS

Code and aggregate results for *Federated Depression Screening with Participant-Level Privacy* (K. M. Alhawiti).

FedMHS trains a shared depression screening model across sites that hold different modalities, with
participant-level distributed differential privacy, conformal referral and a site-shortcut audit.
The paper uses two public corpora: the Androids Corpus (Italian, audio) and EATD (Chinese, audio and text).

## Recompute the paper's main tables (no corpus needed)

```bash
pip install -r requirements.txt
python scripts/paper_tables.py
python scripts/simulate_calibration.py   # Section 4.4: coverage and pool size, synthetic scores only
```

## Tests

```bash
python tests/test_core.py && python tests/test_data.py && python tests/test_torch_grads.py
python scripts/train_federated.py --data synthetic --rounds 20 --target-eps 4   # end-to-end check on synthetic data
```

## Run the experiments

Get both corpora from their authors and accept their terms. They are not redistributed here.

```bash
python scripts/prepare_androids.py --root <Androids-Corpus> --out data/androids
python scripts/extract_features.py --site androids --participants data/androids/participants.csv \
    --segments data/androids/segments.csv --modalities audio --out data/features
python scripts/prepare_eatd.py --root <EATD-Corpus> --out data/eatd_csv
python scripts/extract_features.py --site eatd --participants data/eatd_csv/participants.csv \
    --segments data/eatd_csv/segments.csv --modalities text audio --out data/features

# one split, three seeds: Tables 7 and 8, ablations, held-out sites
DATA=available SITES="androids eatd" SEEDS="0 1 2" ROUNDS=200 N_SHADOW=4 RESULTS=results_real bash run_all.sh
# ten participant-level splits: Tables 4 to 6, Fig. 1
OUT=results_splitrep bash scripts/split_repeat.sh
# silence audit of the Italian corpus
python scripts/silence_audit.py --root <Androids-Corpus>/Interview-Task/audio --out silence.json
```

Splits are drawn from fixed seeds (`fedmhs.data.assign_splits`, seeds 0 to 9), so no speaker list is needed.

## Layout

| Path | Content |
| --- | --- |
| `fedmhs/privacy/accountant.py` | Rényi accountant for the Poisson-sampled Gaussian mechanism |
| `fedmhs/fl/` | clipping and noise, per-block aggregation, simulated secure aggregation |
| `fedmhs/conformal.py` | local and private pooled class-conditional calibration |
| `fedmhs/site_audit.py` | site probe and within-site permutation test |
| `fedmhs/privacy/lira.py` | likelihood-ratio membership inference |
| `results/` | aggregate metrics of every run reported in the paper; per-person predictions and small-subgroup metrics are left out |

Some options (visual features, an Arabic text site, LoRA, gradient inversion, symptom-item heads) are in the
code but were not used in the paper.

## Limits to know before reuse

- Secure aggregation is a **simulation** of the protocol's output, not a cryptographic implementation.
- The reported ε is for the server or an outside observer. A partner site knows its own noise share and faces a
  larger ε (`paper_tables.py` prints both).
- Feature standardisation, the class weight in the loss and the clipping norm are computed from training data
  outside the accounted budget.
- Noise comes from a seeded, non-cryptographic generator so that runs can be repeated. For real patients, use a
  secure source and never publish the seed.
- The personalised model is trained without privacy and must not leave its site.
- Research code. It is not a medical device and must not be used for diagnosis.

## License

The code is released under the MIT License. The corpora are not included and keep their own terms.
