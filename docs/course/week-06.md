# Week 06: Ethics and bias

**Goal.** Measure whether a model treats groups differently, and see how the decision threshold changes who is affected.

You need a tabular CSV with an outcome column (for example hired or not) and a group column (for example gender or age band). Use the dataset your instructor provides, or your own.

## Steps in the app

1. Upload the CSV in **Upload Dataset** and click **Preview Dataset**. Set **Label column** to the outcome.
2. In **Feature columns**, leave out the group column so the model never sees it. Train with **Train & Export**.
3. On the **Evaluate** tab, find the Group fairness card and pick the group in **Group column**. Read the **Rates by group** table.
4. In the Threshold and cost card, pick the **Positive class (the one you act on)** and drag **Decision threshold (flag when P(positive) ≥ threshold)**. Watch the group rates change.
5. Train a second model with the group column included and compare the two tables.

## What to look at

- **Rates by group**: how often each group receives the positive outcome. Large gaps can signal disparate impact even when the model never saw the group column.
- **Proxy features:** columns such as zip code can stand in for a group the model never saw.
- **SHAP feature importance (tabular)**: which columns drive the predictions.

## Business question

Your hiring model never sees gender, yet it selects one gender at a much lower rate. Is the model fair? What would you change (data, features or threshold), and who in the company should approve that change?

Tutorial sections: [Group fairness](../../TUTORIAL.md#group-fairness), [Threshold and cost](../../TUTORIAL.md#threshold-and-cost).
