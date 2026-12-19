# P5: Active Power Forecasting

## Collaborators

- Frederik Sperling Schacksen (https://github.com/FrederikSperling)
- Mathias Østerskov Kejser (https://github.com/GakkiOne)
- David Henning Bach (https://github.com/DrMachoo)
- Mads Møller Pedersen (https://github.com/MadsMoneyCrank)
- Victoria Myrup Pedersen (https://github.com/Venil0u)
- William Strandby Bauer (https://github.com/TheGingong)

This project compares machine-learning models for predicting active power from historical power measurements and weather data. It evaluates MLP, Random Forest, Gradient Boosting, and lagged-value models, then prints their performance metrics and plots the best model's results.

## Requirements

- Python 3.8 or newer
- The dependencies listed in `requirements.txt`
- Power measurements at `src/data/PowerMeasurement2025.csv` (the file is not included in this repository)

Weather data is read from the included `src/data/api_data.csv`.

## Setup and run

From the repository root, install the dependencies and start the program:

```bash
python -m pip install -r requirements.txt
python -m src.codebase.main
```

The program prints model evaluation metrics and opens a plot comparing training and validation performance for the best-performing model.

## Tests

Run the unit tests from the repository root with:

```bash
python -m pytest
```
