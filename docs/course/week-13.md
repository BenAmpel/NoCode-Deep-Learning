# Week 13: Capstone development

**Goal.** Run your capstone dataset through the full workflow and pick the best model with evidence.

## Steps in the app

1. Upload your capstone dataset and click **Preview Dataset**. Fix what the Data Quality Report flags.
2. Click **Get Guided Recommendations** on the **Model** tab and train the suggested baseline with **Train & Export**.
3. On the **Train** tab, open **Cross-validation and search**. In **Model Sweep**, choose several **Models to train and compare** and click **Train Selected Models**.
4. For tabular and time-series data, open **K-Fold Cross-Validation** and click **Run Cross-Validation** on your best model.
5. For tabular data, use **Random Hyperparameter Search** to tune the learning rate and dropout of your best neural network.
6. On **Export & History**, use **Compare Selected Runs** to plot your final candidates.

## What to look at

- **Model comparison table:** the Model Sweep ranks models by the metric you choose in **Sort by metric**.
- **Cross-validation spread:** a model with a high average but a wide spread across folds is less reliable.
- **The baseline:** every later model should beat the guided baseline by a margin that matters.

## Business question

Your best model beats the baseline by 2 percentage points but takes ten times longer to train. Is it worth it for your capstone's business problem? Put the answer in costs and benefits your sponsor would recognize.

Tutorial sections: [Find the best model automatically](../../TUTORIAL.md#find-the-best-model-automatically), [Compare runs](../../TUTORIAL.md#compare-runs).
