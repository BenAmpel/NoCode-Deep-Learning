# Week 07: Time series

**Goal.** Classify signal shapes, then set up a forecast that predicts future values.

## Steps in the app

1. Set **Tutorial modality** to `timeseries`, click **Load Tutorial**, then click **Preview Dataset**. Each row is one signal of 50 time steps.
2. On the **Model** tab, pick a sequence model such as `LSTM` or `TCN` and click **Train & Export**. Read the **Confusion Matrix**.
3. For forecasting, upload your own CSV with one row per time step. Set **Timestamp column (optional)**, the **Feature columns** and **Window size (timeseries)**.
4. In **Split, Subset & Cleaning**, turn on **Forecast future values**, set **Forecast horizon**, and add **Lag features** or a **Rolling statistics window**.
5. On the **Model** tab, set **Task** to `regression` and train.

## What to look at

- **Regression diagnostics (Predicted vs Actual · Residuals)**: points near the diagonal are accurate forecasts. Patterns in the residuals mean the model misses something, such as a weekly cycle.
- **Window size (timeseries)**: a longer window gives more history but fewer training examples.

## Business question

A retailer forecasts next week's demand for one product. Over-forecasting leaves stock on the shelf, and under-forecasting loses sales. Which error would you rather have, and how would that change the model you choose?

Tutorial section: [Time-series data](../../TUTORIAL.md#time-series-data).
