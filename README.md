# Municipal Service Delay Diagnostics

Predicting, at request-creation time, whether a City of Saint-Florent service request
will be completed past its promised deadline (`late_request`).

**Team:** Konstantinos Nikopoulos, Kunaal Atchamah
**Course:** 420-973-VA — Machine Learning for Data Diagnostics

## Headline result

Leak-free Logistic Regression (C=0.01, L1, threshold 0.42): test F1 = 0.444 on the
late class (train F1 0.454, gap 0.010 -> underfitting). Removing the 
`assigned_team` data leakage - which artificially inflates (F1 to 0.858) - is essential to 
ensuring realistic performance and production readiness.

## Reproduce (3 steps)

    python -m venv venv && venv\Scripts\activate      # Windows (mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    jupyter notebook   # open the notebook, then Kernel -> Restart & Run All

SEED = 42 is set once at the top and threaded through every random component.
The headline metric reproduces within +/- 0.01. FLAML's AutoML cell uses a wall-clock
time_budget, so its F1 varies run to run (0.18-0.33); this does not affect the headline LogReg.

## Inputs

- `municipal_service_diagnostics.db` (SQLite, 5 tables) next to the notebook. No CSVs.
