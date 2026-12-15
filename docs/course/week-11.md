# Week 11: Dashboards

**Goal.** Turn a trained model into a one-page summary for managers, and export it as a stand-alone dashboard.

## Steps in the app

1. Train any model (the Iris tutorial is quickest).
2. Open the **Dashboard** tab and read the KPI cards, the **Primary Diagnostic** chart, the **Explainability** chart and the **Recommendations**.
3. Click **Export Streamlit Dashboard**. The status box shows where the file was saved.
4. If Python is installed on your computer, run the two commands the status box shows (`pip install ...` and `streamlit run ...`) to open the dashboard in your browser.

## What to look at

- **Primary Diagnostic**: the app picks the most relevant chart for your task (for example the confusion matrix for classification).
- **Recommendations**: plain-language next steps the app suggests for this run.
- **Training Curves**: whether the model was still improving when training stopped.

## Business question

Your manager has two minutes to decide whether to fund this model. Which three numbers or charts from the dashboard would you show, and what would you leave out?

Tutorial sections: [Dashboard](../../TUTORIAL.md#dashboard), [Export and share a model](../../TUTORIAL.md#export-and-share-a-model).
