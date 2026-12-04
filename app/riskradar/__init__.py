"""Risk Radar - the application part of the project: the early-warning web app.

FastAPI service (`api.py`) + single-page front end (`static/`) on top of the `iaesp`
data-mining library.  It serves one model, the one with the best out-of-sample PR-AUC,
and shows next to each alarm the emerging sequential patterns the firm matches (related signals, not model inputs).
"""
