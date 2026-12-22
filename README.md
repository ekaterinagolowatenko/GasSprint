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

## Reproduce the sprint snapshot

The repository root contains the final Dynamics source and summary results. Download **GasSprint-v1.0.zip** from [Releases](../../releases) for the prepared tensors, checkpoints, per-seed runs and earlier experiments. Check the download against [archive.sha256](archive.sha256). Extract into a fresh directory, then run in a Python virtual environment from the extracted Dynamics folder.

~~~sh
cd Dynamics
python -m pip install -r requirements.txt
python verify.py
python stats.py full
python chart.py
~~~

See [Dynamics.md](Dynamics.md) for retraining instructions. SHA256.txt refers to the extracted Dynamics folder. The archive also includes GasSprint, GasSprint-Team, GasStudy, the earlier heat experiments and SAPFIR submission materials. GasStudy/report.html opens offline.

Data originate from [The Well, turbulent radiative layer](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_2D). See the [upstream model card](MODEL_CARD.md) and [accompanying license](LICENSE-APACHE.txt).
