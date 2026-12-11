# PITWALL — F1 Pit Stop Strategy Simulator

A simple educational F1-inspired strategy comparison app built with Python, Streamlit, NumPy, Pandas and Matplotlib.

## Features
- Configure a circuit, race distance, base pace, pit loss and tyre wear.
- Build Strategy A and Strategy B with one or two pit stops.
- Simulate tyre degradation and a simplified Safety Car period.
- Compare predicted race times using two Matplotlib charts.
- Use the race engineer button to search for the fastest modelled one-stop or two-stop strategy.
- View and download lap-by-lap comparison data as CSV.

## Run locally

Recommended Python version: 3.11–3.13.

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Important note
Track timings, tyre offsets, degradation coefficients and Safety Car effects are illustrative assumptions for an academic simulation. They are not official F1, Pirelli or team data.
