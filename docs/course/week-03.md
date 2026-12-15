# Week 03: Data engineering

**Goal.** Use the app's data checks and cleaning options to prepare a dataset before training.

## Steps in the app

1. Load a dataset of your own (a CSV in **Upload Dataset**) or the Iris tutorial, then click **Preview Dataset**.
2. Read the Data Quality Report under the **Class distribution** chart and note each suggested action.
3. Open **Split, Subset & Cleaning**. Turn on **Auto-clean tabular data**, then choose a **Tabular missing-value strategy** and decide whether to **Clip extreme tabular values**.
4. Pick a **Tabular scaling strategy**, then set the **Validation split** (the share of rows held back for testing).
5. For a text dataset, try the text checkboxes (for example **Remove common stop words**) and compare the before-and-after rows in the Data Quality Lab.
6. Click **Preview Dataset** again and confirm the report is clean.

## What to look at

- **Missing values and duplicates:** the quality report counts them before you train.
- **Class balance:** a very small class may need **Auto-balance class weights** on the Model tab.
- **Use random subset for quick experiments:** a smaller sample for fast trial runs before the full run.

## Business question

Your sales table has 8 percent of rows with a blank income field. Filling the blanks keeps more rows, and dropping them keeps only complete data. Which choice would you defend to an auditor, and why?

Tutorial sections: [Tabular data](../../TUTORIAL.md#tabular-data), [Text data](../../TUTORIAL.md#text-data).
