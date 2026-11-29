"""
DataLens backend package.

The backend is split into small modules, each with one job:

    data_loader.py  - reads and validates uploaded CSV files
    storage.py      - saves uploads safely and keeps recent datasets in memory
    formatting.py   - turns numbers into friendly text and makes data JSON-safe
    analysis.py     - summaries, statistics, data quality checks and observations
    charts.py       - prepares data for Chart.js visualisations
    table.py        - searching, sorting and paging the interactive data table
    assistant.py    - the rule-based "Ask DataLens" question assistant
"""
