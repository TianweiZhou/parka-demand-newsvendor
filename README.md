# parka-demand-newsvendor

This project decides how many units of each product in a new apparel collection to produce. The quantities are fixed five months before any orders arrive. Being short costs more than being over, and total production is capped by factory capacity.

The pipeline:

1. **Clean** the order book: lines with missing quantities, duplicate rows, and the early collections, which behaved very differently.
2. **Forecast** demand separately for each market: a linear trend for the EU, and a damped decline for Russia (after the 2014 ruble crisis).
3. **Split** each market's total by weight class, using shares from past collections, then evenly across the products in each class.
4. **Simulate** how unevenly products in a class sell (some are hits, some duds), using the spread seen in past collections. This runs 40,000 Monte Carlo scenarios.
5. **Optimise** with a newsvendor model: each product is produced up to the point where the cost of one more unit balances the risk of running short.
6. **Fit the capacity**: if the total exceeds capacity, units are cut wherever cutting them costs the least.

In a rolling back-test on five past collections, it cost **24% less** than a naive baseline (€56.5k vs €74.6k).

## Usage
```bash
python3 model.py                    # back-test + unconstrained commitment
python3 model.py --capacity 9000    # commitment under a capacity limit -> commitment.csv
python3 model.py --diagnose season_actuals.csv --out commitment.csv   # error breakdown
```

## Data
The order book and other course files are real company data covered by an NDA, so they are **not included** here. `model.py` needs these files in the same folder:
`parka_orders.csv`, `product_master.csv`, `cost_parameters.csv` and `score.py`.

See [SOLUTION.md](SOLUTION.md) for the full analysis, the issues found, and the results.

Requires Python 3 with pandas and numpy.
