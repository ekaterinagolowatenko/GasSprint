# GasSprint · Forecasting a radiatively cooling gas layer

SAPFIR AI Sprint 2026 · Team 17

Can a learned latent correction improve a frozen Spatial JEPA forecast after the decoder has already trained on its own predictions? We evaluated 50-step rollouts on a 32 × 96 grid across six cooling conditions and three training seeds.

| Model | Mean trajectory RMSE ↓ | Step 50 RMSE ↓ |
| --- | ---: | ---: |
| Persistence | 0.717 | **0.806** |
| Original world model | 1.148 | 1.552 |
| Five-step decoder (M5) | 0.765 | 1.060 |
| M5 + latent flow matching | **0.686** | 0.928 |
| M5 + physics-guided flow matching | 0.695 | 0.902 |

Latent flow matching reduced mean trajectory RMSE by 10.2% relative to M5. At step 50, persistence still outperformed both corrected forecasts.

[Paper](Team17_Paper.pdf) · [Defense slides](Team17_Defense.pptx) · [Protocol](PROTOCOL.md) · [Results](RESULTS.md) · [All metrics](summary.csv)

![Forecast error across horizons](diagnosis.png)

## Rebuild from source

The repository contains the final Dynamics experiment and its prerequisite GasStudy training code. [Results](RESULTS.md) and the CSV tables can be inspected without downloading tensors. The sprint used Windows, Python and curl.exe. Use a fresh checkout for retraining because evaluation writes new results.

1. Obtain the upstream frozen Spatial JEPA checkpoint **jepa_ep0099.pt** from [Vikhrmodels/the-well-diffusion](https://huggingface.co/Vikhrmodels/the-well-diffusion). Put it in the repository root and check its SHA-256 against [archive.sha256](archive.sha256). Training here fits the decoder and correctors. It does not recreate the upstream JEPA weights.
2. In a Python virtual environment, run the following from the repository root. The data scripts request byte ranges from The Well at revision `2ee7756575ff6f90981d0308cbcb6a2ab5995bdc`. Both downloads require network access.

~~~sh
python -m pip install -r requirements.txt
python fetch.py 3
python -c "import fetch; assert not fetch.tasks(3), 'Incomplete download: rerun fetch.py 3'"
python native_data.py
~~~

3. Refit the baselines in base/ and the multi-step decoders and correctors in runs/ for seeds 42, 123 and 2026. Run each command only after the previous one succeeds.

~~~sh
python batch.py fit_seed
python batch.py core
python batch.py flow
python batch.py score
python batch.py original
python stats.py full
python verify.py
python chart.py
~~~

The historical [SHA256.txt](SHA256.txt) describes the original local experiment, including excluded artifacts. Retraining can produce different hashes and scores. The public snapshot excludes all trained weights, datasets and intermediate tensors.

Data originate from [The Well, turbulent radiative layer](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D). See the [upstream model card](MODEL_CARD.md) and [accompanying license](LICENSE-APACHE.txt).
