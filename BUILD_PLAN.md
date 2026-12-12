# Build plan

## Part 1: the basics (gets you a complete, submittable project)
1. "Create the folder layout, requirements.txt and .gitignore. Explain each folder."
2. "Write src/data.py to get the S&P 500 tickers and pull fundamentals from yfinance.
   Test on 10 tickers first, then run all, pausing between requests. Save a dated CSV."
3. "Apply the data rules and show me how many companies each rule removes and how much is missing per column."
4. "Build notebooks/01_eda.ipynb: a short CRISP-DM brief (business goal, what the data does and
   does not represent, approach), then the target distribution, multiples by sector, correlations
   and scatter plots against growth and margins. Save figures. Leave the interpretation cells for me."
5. "Build notebooks/02_modeling.ipynb with the two median baselines, linear regression and a
   decision tree, following the modeling rules. Show one results table."
6. "Review the whole repo for leakage and for anything that breaks on a fresh Restart and Run All."

## Part 2: add what we covered in class
Do these in order and stop when time runs out.
7. Ensembles: "Add random forest and gradient boosting, tuned with cross-validation. Plot feature importance."
8. Nearest neighbors: "Add KNN. Compare it with how a banker picks comparable companies."
9. Clustering: "Cluster companies on fundamentals and test whether cluster-median multiples
   beat sector-median multiples."
10. Text: "In 03_sentiment.ipynb, score recent yfinance headlines with FinBERT, average per company,
    and compare cross-validation error with and without it on the same companies."
11. Optional: a small Streamlit app where you pick a ticker and see actual vs predicted multiple.

## Handoff to the writers
- After step 6: walk them through the data rules, the split and the results table.
- They write in report/paper.md and commit their own sections.

## Limits to state in the paper
- One snapshot in time: it explains today's multiples, it does not forecast them.
- Today's index members only (survivorship bias).
- About 400 companies, so test scores move a lot with the split. Report the cross-validation spread.
- yfinance news is a small set of recent headlines, so a weak sentiment result is plausible.
