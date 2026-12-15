# Week 04: Text analytics

**Goal.** Train a text classifier, clean the text and test it on sentences you write yourself.

## Steps in the app

1. Set **Tutorial modality** to `text`, click **Load Tutorial**, then click **Preview Dataset**. The 20 Newsgroups sample has three topics (space, hockey and politics).
2. In **Split, Subset & Cleaning**, turn on **Lowercase text** and **Remove URLs from text**, then preview again.
3. On the **Model** tab, train the tutorial's `from_scratch` sequence model with **Train & Export**.
4. Switch **Training mode** to `fine-tune`, choose `DistilBERT` and train again. Expect this run to take longer.
5. On **Try Your Model**, open the **Text** sub-tab, type a sentence in **Enter text** and click **Predict**.

## What to look at

- **Confusion Matrix:** which topics blur together.
- **Confidence scores:** a low top score means the model is unsure, which is common for sentences that mix topics.
- **Pretrained or from scratch:** compare the accuracy and the training time of the two runs.

## Business question

A support team wants to route tickets to billing, technical or sales queues automatically. Using your two runs, which model would you deploy, and what accuracy would you need before you trust it without a person checking each ticket?

Tutorial sections: [Text data](../../TUTORIAL.md#text-data), [Language Model](../../TUTORIAL.md#language-model) (labels text without training, when a model server is available).
