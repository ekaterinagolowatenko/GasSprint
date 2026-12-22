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

## Exploring the experiments

The repository root contains the final Dynamics source, metrics and submission materials. The [release assets](https://github.com/ekaterinagolowatenko/GasSprint/releases) include the multi-stage source snapshot. Start with Dynamics/RESULTS.md and open GasStudy/report.html offline to explore earlier experiments.

The Git tree excludes model weights and tensor datasets. Running verify.py or retraining requires the original inputs and checkpoints described in [Dynamics.md](Dynamics.md). SHA256.txt lists the full Dynamics experiment files, including local artifacts. The release page gives checksums for its downloadable assets.

Data originate from [The Well, turbulent radiative layer](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D). See the [upstream model card](MODEL_CARD.md) and [accompanying license](LICENSE-APACHE.txt).
