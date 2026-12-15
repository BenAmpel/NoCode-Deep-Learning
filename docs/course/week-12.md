# Week 12: Deployment

**Goal.** Package a trained model so other software can use it, and document it.

## Steps in the app

1. Train a model with **Train & Export**. The bundle is saved automatically.
2. Open **Export & History** and copy the **Saved bundle path**.
3. Click **Generate FastAPI Server**. The status box lists the commands to start a local web service and the address of its test page.
4. Click **Generate Model Card** and read the card it writes.
5. Click **Generate Docker Bundle** if your team uses Docker containers.
6. Open the bundle folder and read `RUN_RECORD.md`, the record of the data, settings and results behind the model.

## What to look at

- **The bundle:** the model file, `labels.json` and `preprocessing.json` travel together, so the deployed model processes inputs exactly as it did in training.
- **The model card:** intended use, training data and performance in one page.
- **Local only:** the generated server listens only on your own computer until someone configures it for wider use.

## Business question

Your model will score loan applications in a live system. What would you monitor after deployment, and when would you retrain it?

Tutorial section: [Export and share a model](../../TUTORIAL.md#export-and-share-a-model).
