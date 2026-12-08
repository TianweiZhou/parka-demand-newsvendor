"""
MBAN 5110 hackathon - L1491 production commitment model.

    python model.py                      # uncapacitated commitment + back-test
    python model.py --capacity 8000      # commitment under the announced capacity

CAPACITY below is the single place to set the announced capacity (or pass --capacity).

Pipeline
  1. Clean the order book (missing quantities, duplicate rows, ramp-up era collections).
  2. Forecast collection demand per market: EU (trend) and Russia (declining since the
     2014 ruble crisis) are modelled separately because they buy different weight classes.
  3. Split each market's total across weight classes using the per-SKU class shares seen
     in past collections, then evenly across the SKUs of a class (no reliable within-class
     signal: list price does not explain which SKU wins).
  4. Uncertainty: SKU demand = forecast x within-class "hit/dud" factor x total-level error,
     both drawn from the empirical history (Monte Carlo).
  5. Newsvendor: commit each SKU at its critical fractile Cs/(Cs+Co).
  6. Capacity: if the total exceeds capacity, find the shadow price lambda so that every SKU
     sits at fractile (Cs-lambda)/(Cs+Co); units are removed where they cost least.
"""
import argparse
import numpy as np
import pandas as pd

from score import score

# ------------------------------------------------------------------ settings
CAPACITY = None          # <-- set the announced capacity here (units), or pass --capacity
TARGET = "L1491"
FIRST_STABLE = "L1325"   # collections before this are the ramp-up era (see SOLUTION.md)
N_SIM = 40_000
SEED = 7

# Russia: damped continuation of the recent decline. rho=0 -> persistence (last value),
# rho=1 -> full last-period growth rate repeated.
RU_DAMPING = 0.5
# Class demand scales with n_skus**BETA; 1.0 back-tested best (more SKUs -> more class demand),
# the collection total is then re-normalised, so extra SKUs cannibalise the other classes.
BETA = 1.0
# Extra total-level (collection) uncertainty, log-sd (back-test: 0-0.15 all within 3%).
TOTAL_SIGMA = 0.05

FILES = dict(orders="parka_orders.csv", master="product_master.csv",
             costs="cost_parameters.csv")


# ------------------------------------------------------------------ data
def load():
    orders = pd.read_csv(FILES["orders"], dtype=str)
    master = pd.read_csv(FILES["master"])
    costs = pd.read_csv(FILES["costs"])
    master["opens"] = pd.to_datetime(master.order_window_opens, format="%d.%m.%Y")
    return orders, master, costs


def clean(orders, master):
    o = orders.copy()
    o["qty"] = pd.to_numeric(o["items"], errors="coerce")       # '\N' -> NaN
    o = o[o.qty.notna() & (o.qty > 0)]                           # 346 lines with no quantity
    o = o.drop_duplicates()                                      # exact duplicate lines
    o = o.merge(master[["Product Code", "collection", "weight_class"]], on="Product Code")
    o["market"] = np.where(o["Customer Country Code"] == "RU", "RU", "EU")
    return o


def collection_order(master):
    return master.groupby("collection").opens.min().sort_values().index.tolist()


# ------------------------------------------------------------------ forecast
def forecast(o, master, train, target):
    """Point forecast per SKU of `target`, using only collections in `train` (ordered)."""
    d = o[o.collection.isin(train)]
    n = master[master.collection.isin(train)].groupby(["collection", "weight_class"]).size()

    # 1. market totals
    tot = d.pivot_table(index="collection", columns="market", values="qty",
                        aggfunc="sum").reindex(train).fillna(0)
    x = np.arange(len(train))
    eu = tot["EU"].values
    if len(train) >= 3:
        b, a = np.polyfit(x, eu, 1)
        eu_f = a + b * len(train)
    else:
        eu_f = eu.mean()
    ru = tot["RU"].values
    g = ru[-1] / ru[-2] if len(ru) >= 2 and ru[-2] > 0 else 1.0
    ru_f = ru[-1] * min(g, 1.0) ** RU_DAMPING      # only damp declines, never extrapolate growth
    totals = {"EU": eu_f, "RU": ru_f}

    # 2. per-SKU class weight per market: (class units / market units) / n_class**BETA,
    #    averaged over training collections
    cls = d.pivot_table(index=["collection", "market"], columns="weight_class",
                        values="qty", aggfunc="sum").fillna(0)
    share = cls.div(cls.sum(axis=1), axis=0)
    nn = n.unstack().reindex(share.index.get_level_values(0))
    nn.index = share.index
    w_per_sku = (share / nn ** BETA).groupby(level="market").mean()

    tm = master[master.collection == target].copy()
    n_t = tm.groupby("weight_class").size()
    out = pd.Series(0.0, index=tm["Product Code"].values)
    for mk, T in totals.items():
        cw = w_per_sku.loc[mk] * n_t ** BETA                       # class weight in target
        cw = cw / cw.sum()
        per_sku = T * cw / n_t
        out += tm.weight_class.map(per_sku).values
    return out, totals


def dud_factors(o, master, train):
    """Empirical within-class factor: SKU units / mean SKU units of its class & collection."""
    d = o[o.collection.isin(train)].groupby(["collection", "Product Code"]).qty.sum()
    m = master[master.collection.isin(train)].set_index("Product Code")
    s = pd.DataFrame({"qty": d.reset_index(level=0, drop=True)}).reindex(m.index).fillna(0)
    s["collection"], s["wc"] = m.collection, m.weight_class
    s["r"] = s.qty / s.groupby(["collection", "wc"]).qty.transform("mean")
    return s.r.values


# ------------------------------------------------------------------ decision
def simulate(point, factors, rng):
    """Demand draws, shape (n_sku, N_SIM). The same factor draws are reused for every SKU
    (common random numbers): costs are separable per SKU, so only the marginals matter,
    and identical SKUs then get identical commitments instead of Monte Carlo noise."""
    r = np.broadcast_to(rng.choice(factors, size=N_SIM), (len(point), N_SIM))
    t = np.exp(rng.normal(-TOTAL_SIGMA ** 2 / 2, TOTAL_SIGMA, size=N_SIM))
    return point.values[:, None] * r * t[None, :]


def commit_units(draws, cs, co, capacity=None):
    """Newsvendor per SKU; if capacity binds, equalise the shadow price lambda."""
    srt = np.sort(draws, axis=1)

    def q_at(lam):
        f = np.clip((cs - lam) / (cs + co), 0, 1)
        idx = np.clip((f * (srt.shape[1] - 1)).astype(int), 0, srt.shape[1] - 1)
        return np.where(f > 0, srt[np.arange(len(cs)), idx], 0.0)

    q = q_at(0.0)
    lam = 0.0
    if capacity is not None and q.sum() > capacity:
        lo, hi = 0.0, float(cs.max())
        for _ in range(60):
            lam = (lo + hi) / 2
            if q_at(lam).sum() > capacity:
                lo = lam
            else:
                hi = lam
        lam = hi
        q = q_at(lam)
    q = np.floor(q).astype(int)
    if capacity is not None:   # hand out leftover units by highest marginal value
        while q.sum() < capacity:
            mv = cs * (srt > q[:, None]).mean(1) - co * (srt <= q[:, None]).mean(1)
            i = int(np.argmax(mv))
            if mv[i] <= 0:
                break
            q[i] += 1
    return q, lam


def expected_cost(draws, q, cs, co):
    left = np.clip(q[:, None] - draws, 0, None)
    short = np.clip(draws - q[:, None], 0, None)
    return (left.mean(1) * co + short.mean(1) * cs)


def plan(o, master, costs, train, target, capacity=None, quantile=True):
    point, totals = forecast(o, master, train, target)
    c = costs.set_index("Product Code").loc[point.index]
    cs, co = c.shortfall_cost_per_unit.values, c.leftover_cost_per_unit.values
    if not quantile:
        q = np.round(point.values).astype(int)
        if capacity is not None and q.sum() > capacity:
            q = np.floor(q * capacity / q.sum()).astype(int)
        return point, q, totals, None, 0.0
    rng = np.random.default_rng(SEED)
    draws = simulate(point, dud_factors(o, master, train), rng)
    q, lam = commit_units(draws, cs, co, capacity)
    return point, q, totals, draws, lam


# ------------------------------------------------------------------ back-test
def backtest(o, orders, master, costs, verbose=True):
    cols = collection_order(master)
    stable = cols[cols.index(FIRST_STABLE):cols.index(TARGET)]
    rows = []
    for k in range(2, len(stable)):
        tgt, train = stable[k], stable[:k]
        point, _, _, _, _ = plan(o, master, costs, train, tgt, quantile=False)
        variants = {
            "naive: mean SKU of last collection": None,
            "class+market point forecast": np.round(point.values).astype(int),
            "class+market + newsvendor": plan(o, master, costs, train, tgt)[1],
        }
        last = o[o.collection == train[-1]].qty.sum() / (master.collection == train[-1]).sum()
        variants["naive: mean SKU of last collection"] = np.full(len(point), round(last))
        for name, q in variants.items():
            cm = pd.DataFrame({"Product Code": point.index, "commit_units": q})
            _, t = score(cm, orders, costs, master=master, collection=tgt)
            rows.append(dict(target=tgt, method=name, cost=t["TOTAL_COST"],
                             committed=t["committed"], actual=t["actual"],
                             fill=t["fill_rate"]))
    bt = pd.DataFrame(rows)
    if verbose:
        print("\nBack-test (rolling origin, stable era, realised cost via score.py):")
        print(bt.pivot(index="target", columns="method", values="cost").round(0).to_string())
        print(bt.groupby("method").cost.sum().round(0).rename("TOTAL").to_string())
    return bt


# ------------------------------------------------------------------ diagnosis (after 20:05)
def diagnose(actuals_path, commit_path, master, costs, point, totals):
    """Split the forecast error into levels: market totals, weight-class mix, SKU within class."""
    act = pd.read_csv(actuals_path, dtype=str)
    commit = pd.read_csv(commit_path)
    _, t = score(commit, act, costs, master=master, collection=TARGET)
    print("\nRealised:", {k: round(v, 3) if isinstance(v, float) else v for k, v in t.items()})

    a = clean(act, master)
    a = a[a.collection == TARGET]
    print("\n1) Market totals (anticipable in part: trend + Russia):")
    for mk in ["EU", "RU"]:
        print(f"   {mk}: forecast {totals[mk]:,.0f}  actual {a[a.market == mk].qty.sum():,.0f}")
    wc = master.set_index("Product Code").weight_class
    f = pd.DataFrame({"forecast": point})
    f["actual"] = a.groupby("Product Code").qty.sum().reindex(f.index).fillna(0)
    f["wc"] = wc.loc[f.index]
    cls = f.groupby("wc")[["forecast", "actual"]].sum()
    print("\n2) Weight-class mix (anticipable in part: Russia -> heavyweights):")
    print(cls.round(0).to_string())
    f["actual_if_class_known"] = f.groupby("wc").actual.transform("mean")
    print("\n3) Within-class SKU hit/dud (not anticipable: no SKU-level signal before orders):")
    f["sku_dev"] = f.actual - f.actual_if_class_known
    print(f.round(0).to_string())


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capacity", type=float, default=CAPACITY)
    ap.add_argument("--no-backtest", action="store_true")
    ap.add_argument("--out", default="commitment.csv")
    ap.add_argument("--diagnose", metavar="ACTUALS_CSV",
                    help="after release: decompose the error of --out against these actuals")
    a = ap.parse_args()

    orders, master, costs = load()
    o = clean(orders, master)
    cols = collection_order(master)
    train = cols[cols.index(FIRST_STABLE):cols.index(TARGET)]

    if a.diagnose:
        point, _, totals, _, _ = plan(o, master, costs, train, TARGET, quantile=False)
        diagnose(a.diagnose, a.out, master, costs, point, totals)
        return

    if not a.no_backtest:
        backtest(o, orders, master, costs)

    point, q_free, totals, draws, _ = plan(o, master, costs, train, TARGET)
    c = costs.set_index("Product Code").loc[point.index]
    cs, co = c.shortfall_cost_per_unit.values, c.leftover_cost_per_unit.values
    cap = a.capacity
    if cap is not None:
        q, lam = commit_units(draws, cs, co, cap)
    else:
        q, lam = q_free, 0.0

    wc = master.set_index("Product Code").loc[point.index, "weight_class"].values
    res = pd.DataFrame({
        "Product Code": point.index, "weight_class": wc,
        "forecast_mean": point.round(0).astype(int).values,
        "critical_ratio": (cs / (cs + co)).round(3),
        "newsvendor_units": q_free, "commit_units": q,
        "cut_units": q_free - q,
        "exp_cost_free": expected_cost(draws, q_free, cs, co).round(0),
        "exp_cost_commit": expected_cost(draws, q, cs, co).round(0),
    })
    print(f"\nL1491 market forecast: EU {totals['EU']:,.0f}  RU {totals['RU']:,.0f}  "
          f"total {sum(totals.values()):,.0f}")
    print(res.to_string(index=False))
    print(f"\nnewsvendor total {q_free.sum():,}   committed {q.sum():,}   capacity {cap}   "
          f"shadow price lambda {lam:.2f} EUR/unit")
    print(f"expected cost: unconstrained {res.exp_cost_free.sum():,.0f}  "
          f"committed {res.exp_cost_commit.sum():,.0f}")
    if cap is not None:
        assert q.sum() <= cap, "capacity violated"
    res[["Product Code", "commit_units"]].to_csv(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
