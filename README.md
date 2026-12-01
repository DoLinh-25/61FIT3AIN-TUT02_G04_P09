# Autonomous Campus Delivery Agent (P09)

Tabular Q-learning simulation, interactive Streamlit dashboard, and experiment suite for autonomous package pickup and delivery (`S -> P -> G`) across deterministic grid maps while avoiding walls (`#`) and hazardous cells (`D`).

## Repository
- GitHub: `https://github.com/vinhnt21/ain-projects/tree/main/project-09-delivery-agent`

## Environment & Requirements
- **Python version:** Python 3.11 (tested with Python 3.11.9 on Windows 64-bit)
- **Mode:** Runs completely offline without external LLM APIs.

Install dependencies from the `code/` directory:

```bash
pip install -r requirements.txt
```
## Reproduce Experiments & Figures
From the `code/` directory, run the scripts below to reproduce the evaluation summaries and figures used in the report:

```bash
streamlit run starter/app.py
python starter/run_experiments.py
python scripts/analyze_qlearning.py
python scripts/plot_ablation.py
python scripts/plot_performance.py
python scripts/draw_chart.py
```