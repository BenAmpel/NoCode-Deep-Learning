# Week 01: Introduction

**Goal.** Install the app, learn its layout and train your first image classifier on handwritten digits.

## Steps in the app

1. Install and open the app ([Install the app](../../TUTORIAL.md#install-the-app)). Leave **Workspace mode** on **Guided**.
2. Set **Tutorial modality** to `image` and click **Load Tutorial**. The app downloads MNIST (10 digit classes, about 12 MB) on first use.
3. On the **Data** tab, click **Preview Dataset** and read the **Dataset summary** and **Class distribution** chart.
4. On the **Train** tab, click **Train & Export**. The tutorial trains a small `TinyCNN` for 5 epochs.
5. On the **Evaluate** tab, read the validation accuracy and the **Confusion Matrix**.

## What to look at

- **Accuracy**: the share of held-out digits the model labels correctly.
- **Confusion Matrix**: which digits the model mixes up (for example 4 and 9) and why a person might mix them up too.
- **Loss & accuracy curves**: on the Train tab, loss should fall and accuracy rise across epochs.

## Business question

A bank reads handwritten amounts on cheques. Your model reaches, say, 97 percent accuracy. What does a 3 percent error rate mean at 10,000 cheques a day, and which mistakes in the confusion matrix would cost the bank the most?

Tutorial sections: [Find your way around](../../TUTORIAL.md#find-your-way-around), [Image data](../../TUTORIAL.md#image-data).
