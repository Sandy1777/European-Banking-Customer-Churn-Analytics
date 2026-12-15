# Customer Segmentation & Churn Pattern Analytics in European Banking

A portfolio-ready descriptive analytics project using the supplied 10,000-row customer dataset.

## Contents
- `data/European_Bank.csv` — supplied dataset
- `run_analysis.py` — validation, segmentation, KPI tables and chart generation
- `app.py` — interactive Streamlit dashboard
- `reports/` — research paper and executive summary (DOCX)
- `outputs/` — precomputed analytical tables and charts

## Setup (Windows)
1. Install Python 3.10 or newer from https://www.python.org/downloads/.
2. Extract this project ZIP.
3. Open Command Prompt in the extracted `European_Banking_Churn_Project` folder.
4. Create a virtual environment:
   `python -m venv .venv`
5. Activate it:
   `.venv\Scripts\activate`
6. Install dependencies:
   `python -m pip install -r requirements.txt`

## Run the analysis
`python run_analysis.py`

Tables and charts are saved in the `outputs` folder.

## Run the dashboard
`streamlit run app.py`

The app should open in your browser. Stop it with `Ctrl+C` in Command Prompt.

## Segmentation definitions
- Age: Under 30 (18–29), 30–45, 46–60, 60+ (61 and above).
- Credit score: Low (<580), Medium (580–699), High (700+).
- Tenure: New (0–3 years), Mid-term (4–7), Long-term (8–10).
- Balance: Zero balance; Low balance (positive balance below the positive-balance 75th percentile); High balance (at/above that threshold).
- High-value proxy: positive balance at/above the positive-balance 75th percentile. This is not a true profitability measure.

## Important interpretation notes
- `Exited` is treated as the churn label (1 = churned, 0 = retained).
- The dataset contains only Year 2025. It is a single-period snapshot, not a time series.
- Results are descriptive associations, not causal explanations or a forward-looking churn prediction model.
- Account balance is not bank revenue, profit, or customer lifetime value.
- The data contains customer identifiers and surnames. Do not publish identifiable row-level data.

## Submission checklist
- Run `python run_analysis.py` successfully.
- Run `streamlit run app.py` and check each tab and filter.
- Review the DOCX reports and replace the student/institution placeholders.
- Add screenshots of the dashboard to your final submission if required.
- Include a brief note on the dataset source and access date in the final submission.
