# Week 08: Recommender systems

**Goal.** Build a simple recommender from a classifier, because the app has no dedicated recommender model.

The app does not include collaborative filtering or matrix factorization (the methods behind most product recommenders). For those, use the course notebook. In the app you can build a pointwise recommender instead: a model that scores each customer and product pair, then keeps the top few products per customer.

## Steps in the app

1. Prepare a CSV with one row per customer and product pair, a few features (for example price, category and past purchases) and a label such as `bought` (yes or no).
2. Upload it, click **Preview Dataset**, choose **Feature columns** without the ID columns, and train a classifier with **Train & Export**.
3. Prepare a second CSV of candidate pairs you want to score, with the same feature columns.
4. On **Try Your Model**, open the **Batch** sub-tab. Upload the candidates in **Tabular CSV (tabular bundles only)** and pick the **ID column**.
5. Set **Rank by (optional, tabular)** to the customer column and **Top k** to 3. Click **Run Batch Prediction**, then **Save CSV to outputs/**.

## What to look at

- **The rank column:** 1 is the product the model rates most likely to be bought for that customer.
- **The prob_ columns:** the probability for each class, which the app uses for ranking.
- **ROC / AUC Curves:** how well the model separates bought from not bought.

## Business question

Your recommender suggests the 3 products each customer is most likely to buy. Why might those be products the customer would have bought anyway, and how would you measure the extra sales the recommendations create?

Tutorial section: [Try your model on new data](../../TUTORIAL.md#try-your-model-on-new-data).
