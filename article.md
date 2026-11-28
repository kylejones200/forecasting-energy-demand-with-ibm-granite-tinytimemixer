---
author: "Kyle Jones"
date_published: "March 17, 2025"
date_exported_from_medium: "November 10, 2025"
canonical_link: "https://medium.com/@kyle-t-jones/forecasting-energy-demand-with-ibm-granite-tinytimemixer-abd16836238a"
---

# Forecasting Energy Demand with IBM Granite TinyTimeMixer Energy demand forecasting has always been a challenge, especially for
large-scale grids like ERCOT. With volatile consumption patterns...

### Forecasting Energy Demand with IBM Granite TinyTimeMixer 

Energy demand forecasting has always been a challenge, especially for large-scale grids like ERCOT. With volatile consumption patterns, changing weather conditions, and economic fluctuations, predicting energy needs requires models that are accurate, fast, and adaptable. That's where IBM's TinyTimeMixer (TTM) comes in.

TTM is a group of compact, pre-trained models for time series forecasting. TTM delivers state-of-the-art forecasts with just a fraction of the computational load of other LLM for time series models. It's built for real-world use --- small enough to run on a laptop but powerful enough to outperform traditional models in zero-shot and few-shot learning scenarios.

I tested Granite TTM on ERCOT's energy demand data. ERCOT (Electric Reliability Council of Texas) manages the power grid for most of Texas, balancing supply and demand across millions of households and businesses. Accurate forecasting here isn't just a convenience --- it's critical for grid stability and cost efficiency.

### Setting Up the Model
TTM comes in multiple versions. The latest release, TTM r2.1, has been trained on an enormous dataset of about a billion time series samples. For this experiment, I used the TTM-512--96 model, meaning it takes 512 historical data points as input and predicts the next 96.

IBM makes it easy to get started with TTM. A simple call to `get_model()` automatically selects the right pre-trained version based on the input context length and forecast horizon. The setup looks like this:

```python
from tsfm_public.toolkit.get_model import get_model
TTM_MODEL_PATH = "ibm-granite/granite-timeseries-ttm-r2"
context_length = 512
forecast_length = 96
model = get_model(TTM_MODEL_PATH, context_length=context_length, prediction_length=forecast_length)
# Helpers and globals from IBM's ttm_getting_started notebook (not part of tsfm_public)
import math
import os
import tempfile
import pandas as pd
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed
from tsfm_public import TrackingCallback, count_parameters, get_datasets
from tsfm_public.toolkit.visualization import plot_predictions
SEED = 42
set_seed(SEED)
OUT_DIR = "ttm_finetuned_models/"
split_config = {"train": 0.7, "test": 0.2}  # remaining 10% is validation
# Hourly ERCOT demand with columns datetime, demand_mw
data = pd.read_csv("ercot_hourly_demand.csv", parse_dates=["datetime"])
def _plot_indices(dset, wanted=(685, 118, 902, 1984, 894, 967, 304, 57, 265, 1015)):
    return [i for i in wanted if i < len(dset)] or [0]
# Adapted from IBM granite-tsfm notebooks/hfdemo/ttm_getting_started.ipynb (Apache-2.0)
def zeroshot_eval(dataset_name, batch_size, context_length=512, forecast_length=96):
    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=forecast_length,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard",
    )
    zeroshot_model = get_model(
        TTM_MODEL_PATH,
        context_length=context_length,
        prediction_length=forecast_length,
        freq_prefix_tuning=False,
        freq=None,
        prefer_l1_loss=False,
        prefer_longer_context=True,
    )
    dset_train, dset_valid, dset_test = get_datasets(
        tsp, data, split_config, use_frequency_token=zeroshot_model.config.resolution_prefix_tuning
    )
    temp_dir = tempfile.mkdtemp()
    zeroshot_trainer = Trainer(
        model=zeroshot_model,
        args=TrainingArguments(
            output_dir=temp_dir,
            per_device_eval_batch_size=batch_size,
            seed=SEED,
            report_to="none",
        ),
    )
    print("+" * 20, "Test MSE zero-shot", "+" * 20)
    zeroshot_output = zeroshot_trainer.evaluate(dset_test)
    print(zeroshot_output)
    predictions_dict = zeroshot_trainer.predict(dset_test)
    print(predictions_dict.predictions[0].shape)
    plot_predictions(
        model=zeroshot_trainer.model,
        dset=dset_test,
        plot_dir=os.path.join(OUT_DIR, dataset_name),
        plot_prefix="test_zeroshot",
        indices=_plot_indices(dset_test),
        channel=0,
    )
    return zeroshot_output
def fewshot_finetune_eval(
    dataset_name,
    batch_size,
    learning_rate,
    context_length=512,
    forecast_length=96,
    fewshot_percent=5,
    freeze_backbone=True,
    num_epochs=50,
    save_dir=OUT_DIR,
    loss="mse",
    quantile=0.5,
):
    out_dir = os.path.join(save_dir, dataset_name)
    print("-" * 20, f"Running few-shot {fewshot_percent}%", "-" * 20)
    tsp = TimeSeriesPreprocessor(
        **column_specifiers,
        context_length=context_length,
        prediction_length=forecast_length,
        scaling=True,
        encode_categorical=False,
        scaler_type="standard",
    )
    finetune_forecast_model = get_model(
        TTM_MODEL_PATH,
        context_length=context_length,
        prediction_length=forecast_length,
        freq_prefix_tuning=False,
        freq=None,
        prefer_l1_loss=False,
        prefer_longer_context=True,
        loss=loss,
        quantile=quantile,
    )
    dset_train, dset_val, dset_test = get_datasets(
        tsp,
        data,
        split_config,
        fewshot_fraction=fewshot_percent / 100,
        fewshot_location="first",
        use_frequency_token=finetune_forecast_model.config.resolution_prefix_tuning,
    )
    if freeze_backbone:
        print("Number of params before freezing backbone", count_parameters(finetune_forecast_model))
        for param in finetune_forecast_model.backbone.parameters():
            param.requires_grad = False
        print("Number of params after freezing the backbone", count_parameters(finetune_forecast_model))
    print(f"Using learning rate = {learning_rate}")
    finetune_forecast_args = TrainingArguments(
        output_dir=os.path.join(out_dir, "output"),
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        do_eval=True,
        eval_strategy="epoch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        dataloader_num_workers=0,
        report_to="none",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        logging_dir=os.path.join(out_dir, "logs"),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
    )
    early_stopping_callback = EarlyStoppingCallback(
        early_stopping_patience=10,
        early_stopping_threshold=1e-5,
    )
    tracking_callback = TrackingCallback()
    optimizer = AdamW(finetune_forecast_model.parameters(), lr=learning_rate)
    scheduler = OneCycleLR(
        optimizer,
        learning_rate,
        epochs=num_epochs,
        steps_per_epoch=math.ceil(len(dset_train) / (batch_size)),
    )
    finetune_forecast_trainer = Trainer(
        model=finetune_forecast_model,
        args=finetune_forecast_args,
        train_dataset=dset_train,
        eval_dataset=dset_val,
        callbacks=[early_stopping_callback, tracking_callback],
        optimizers=(optimizer, scheduler),
    )
    finetune_forecast_trainer.train()
    print("+" * 20, f"Test MSE after few-shot {fewshot_percent}% fine-tuning", "+" * 20)
    finetune_forecast_trainer.model.loss = "mse"
    fewshot_output = finetune_forecast_trainer.evaluate(dset_test)
    print(fewshot_output)
    plot_predictions(
        model=finetune_forecast_trainer.model,
        dset=dset_test,
        plot_dir=os.path.join(OUT_DIR, dataset_name),
        plot_prefix="test_fewshot",
        indices=_plot_indices(dset_test),
        channel=0,
    )
    return fewshot_output
```

The context window (512 in this case) is HUGELY important for the forecasting. We are not training a model --- it is already trained. We are just using the model for inference.

Once the model was ready, I loaded ERCOT's energy demand dataset. This dataset contains historical electricity consumption measurements at different time intervals. Preprocessing was straightforward, using IBM's `TimeSeriesPreprocessor`:

```python
from tsfm_public import TimeSeriesPreprocessor

column_specifiers = {
    "timestamp_column": "datetime",
    "target_columns": ["demand_mw"],
    "id_columns": [],
    "control_columns": [],
}
tsp = TimeSeriesPreprocessor(
    **column_specifiers,
    context_length=context_length,
    prediction_length=forecast_length,
    scaling=True
)
```

### Zero-Shot Forecasting
One of TTM's biggest advantages is its zero-shot forecasting capability. Normally, a forecasting model needs to be trained on a dataset before it can make predictions. TTM skips that step entirely. It has already been pre-trained on a massive corpus of time series data, allowing it to generate meaningful forecasts out of the box.

Running a zero-shot forecast was as simple as calling `zeroshot_eval()`:

``` 
zeroshot_eval(
    dataset_name="ercot_energy",
    context_length=context_length,
    forecast_length=forecast_length,
    batch_size=64
)
```

Without any training on ERCOT data, TTM produced surprisingly accurate predictions. The model's pretraining on diverse time series allowed it to generalize well to unseen data.

MSE: 0.3628121316432953


### Few-Shot Fine-Tuning
Zero-shot forecasting is useful, but fine-tuning the model on domain-specific data improves accuracy. TTM is designed to learn quickly, requiring just 5% of the dataset to achieve performance comparable to models trained on the full dataset.

Fine-tuning involved training the model on a small subset of ERCOT's energy demand history:

``` 
fewshot_finetune_eval(
    dataset_name="ercot_energy",
    context_length=context_length,
    forecast_length=forecast_length,
    batch_size=64,
    fewshot_percent=5,
    learning_rate=0.001
)
```

The results were impressive. With minimal training, TTM adapted to ERCOT's demand patterns, refining its predictions. The mean squared error (MSE) dropped significantly compared to the zero-shot approach.

MSE: 0.36187952756881714


I ran the same thing with a context window of 1024. The MSE was lower.


<figcaption>Lower MSE is better. Longer context window is better.</figcaption>


Energy demand forecasting directly impacts operational decisions in power generation and distribution. Overestimating demand leads to wasted resources and higher costs, while underestimating can cause shortages and blackouts. Traditional forecasting models require extensive training and computational power, making real-time adaptation difficult.

TTM changes that. It delivers fast, accurate forecasts with minimal training, making it ideal for dynamic environments like ERCOT. And because it's lightweight, it doesn't need a GPU cluster --- it can run on a standard laptop or a single GPU instance.

IBM Granite TinyTimeMixer proves that smaller models can perform well on specialisted tasks. For ERCOT and similar energy grids, TTM offers a practical, efficient solution to forecasting challenges.

If you're working with time series data and need a lightweight yet powerful forecasting model, give TTM a shot. It's open-source, easy to use, and surprisingly effective.

Resources:

- [[IBM Granite TTM Repository](https://github.com/ibm-granite/granite-tsfm)]
- [[TTM Model on PyPI](https://pypi.org/project/granite-tsfm/)]
- [[TTM NeurIPS 2024 Paper](https://arxiv.org/abs/XXXXXX)]
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass
import torch

np.random.seed(42)
plt.rcParams.update({
    'axes.grid': False,'font.family': 'serif','axes.spines.top': False,'axes.spines.right': False,'axes.linewidth': 0.8})

def save_fig(path: str):
    plt.tight_layout(); plt.savefig(path, bbox_inches='tight'); plt.close()

@dataclass
class Config:
    csv_path: str = "2001-2025 Net_generation_United_States_all_sectors_monthly.csv"
    freq: str = "MS"
    context_len: int = 512
    horizon: int = 8


def load_series(cfg: Config) -> pd.Series:
    p = Path(cfg.csv_path)
    df = pd.read_csv(p, header=None, usecols=[0,1], names=["date","value"], sep=",")
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    s = df.dropna().sort_values("date").set_index("date")["value"].asfreq(cfg.freq)
    return s.astype(float)


def build_input_context(y: pd.Series, end_ts: pd.Timestamp, context_len: int) -> torch.Tensor:
    ctx = y.loc[:end_ts].values.astype(np.float32)
    if len(ctx) >= context_len:
        ctx = ctx[-context_len:]
    else:
        pad = np.zeros(context_len - len(ctx), dtype=np.float32)
        ctx = np.concatenate([pad, ctx])
    x = torch.tensor(ctx, dtype=torch.float32).view(1, context_len, 1)
    return x


def main():
    from tsfm_public.toolkit.get_model import get_model
    from tsfm_public.toolkit.time_series_preprocessor import TimeSeriesPreprocessor

    cfg = Config()
    y = load_series(cfg)

    end_2024 = pd.Timestamp("2024-12-01")
    jan_2025 = pd.Timestamp("2025-01-01")
    aug_2025 = pd.Timestamp("2025-08-01")

    y_act = y.loc[jan_2025:aug_2025]

    model = get_model(
        'ibm-granite/granite-timeseries-ttm-r2',
        context_length=cfg.context_len,
        prediction_length=cfg.horizon,
        freq='W'
    )
    # ensure prediction_filter_length matches our horizon
    if hasattr(model, 'prediction_filter_length'):
        model.prediction_filter_length = cfg.horizon

    x = build_input_context(y, end_2024, cfg.context_len)
    # Build frequency token tensor (fallback to 'W' which is supported in Granite mapping)
    tsp = TimeSeriesPreprocessor(freq='W', context_length=cfg.context_len, prediction_length=cfg.horizon)
    freq_id = tsp.get_frequency_token('W')
    # model expects Long tensor; batch dimension 1
    freq_token = torch.tensor([freq_id], dtype=torch.long)

    with torch.no_grad():
        out = model(x, freq_token=freq_token)
    # Extract forecast array
    if hasattr(out, 'prediction_outputs'):
        yhat = out.prediction_outputs
    else:
        try:
            yhat = out[0]
        except Exception:
            yhat = out
    yhat = np.asarray(yhat).reshape(-1)

    dates = pd.period_range('2025-01', '2025-08', freq='M').to_timestamp()
    fc = pd.Series(yhat[:cfg.horizon], index=dates)

    # Plot greyscale Tufte-style
    start_2024 = pd.Timestamp("2024-01-01")
    y_hist = y.loc[start_2024:end_2024]

    fig, ax = plt.subplots(figsize=(10,5))
    ax.plot(y_hist.index, y_hist.values, color="#888888", lw=1.5)
    ax.axvline(jan_2025, color="#666666", linestyle="--", lw=1)
    if len(y_act):
        ax.plot(y_act.index, y_act.values, color="#444444", lw=1.8)
    ax.plot(fc.index, fc.values, color="#000000", lw=2.0)

    from matplotlib.ticker import MaxNLocator, StrMethodFormatter
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
        ax.set_xlabel('')

    if len(y_hist):
        ax.annotate('History (2024)', xy=(y_hist.index[-1], y_hist.values[-1]), xytext=(6,0), textcoords='offset points', fontsize=9, va='center', ha='left', color='#666666')
    if len(y_act):
        ax.annotate('Actual (Jan–Aug 2025)', xy=(y_act.index[-1], y_act.values[-1]), xytext=(6,0), textcoords='offset points', fontsize=9, va='center', ha='left', color='#444444')
    ax.annotate('Granite TTM', xy=(fc.index[-1], fc.values[-1]), xytext=(6,0), textcoords='offset points', fontsize=9, va='center', ha='left', color='#000000')

    ax.set_title('EIA Net Generation — Granite TTM forecast Jan–Aug 2025')
    save_fig('eia_granite_ttm_last_fold.png')

if __name__ == '__main__':
    main()
```
