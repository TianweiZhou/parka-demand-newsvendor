# L1491 Production Commitment: Solution

## The answer (before the capacity announcement)

| Product | Class | Mean forecast | Critical ratio | **Commit (no cap)** |
|---|---|---:|---:|---:|
| L14916200 | Midweight | 1,102 | 0.75 | **1,392** |
| L14916300 | Midweight | 1,102 | 0.75 | **1,392** |
| L14917500 | Midweight | 1,102 | 0.75 | **1,393** |
| L14917800 | Midweight | 1,102 | 0.75 | **1,392** |
| L14916900 | Lightweight | 958 | 0.80 | **1,273** |
| L14917300 | Lightweight | 958 | 0.80 | **1,275** |
| L14918000 | Lightweight | 958 | 0.81 | **1,277** |
| L14916600 | Heavyweight | 720 | 0.62 | **801** |
| L14917100 | Heavyweight | 720 | 0.62 | **802** |
| L14917200 | Heavyweight | 720 | 0.62 | **802** |
| **Total** | | **9,444** | | **11,799** |

Saved as `commitment_uncapped.csv`. Expected cost is about €9.2k.

**At 19:00**, once capacity is announced, run:

```bash
python3 model.py --capacity <N>
```

This writes `commitment.csv`, which is the file to submit. Its total is always ≤ N.

## Issues found and how each is solved

### A. Data issues ("not cleaned")
| # | Issue | Evidence | Solution |
|---|---|---|---|
| 1 | Missing quantities | 346 lines have `items = \N` (345 of them with value 0). All are in L1070–L1291 | Dropped. `score.py` counts them as 0 anyway |
| 2 | Duplicate lines | 3 exact duplicate rows (a triple for an RU order in L1213, a pair for a CZ order). The 43 repeats of order+product have different delivery dates or quantities, so they are real split deliveries | Exact duplicates removed. The rest kept |
| 3 | The ramp-up era is a different business | L1070–L1291 have 7–17 SKUs and irregular window dates. L1070 is 91% Russian. L1213 orders arrive up to 2 years late. Master list prices of €136–438 are 20–40× the invoiced price, so their cost rows are wrong too | Train only on the **stable era, L1325 onward** (Dec 2012). In those 7 collections: 9–11 SKUs, always 3 Light / 3–4 Mid / 3 Heavy, 9.0–10.1k units each, every order within 121 days of the window opening, and invoice price = list price exactly |
| 4 | Odd countries and currencies | AD, BY, BE, SE, XK, CY, GL, CE and GB are missing from the segments file. There are 9 currencies | These appear only in the early era. We forecast **units**, so currency does not matter |

### B. Modelling issues
| # | Issue | Evidence | Solution |
|---|---|---|---|
| 5 | New SKUs have no history | Each collection is a fresh set of codes | Infer demand from the **collection total → weight class → SKU** structure, which is very stable |
| 6 | Markets drifted ("not all markets behaved consistently") | **Russia**: 3,207 (L1418) → 2,519 → 2,142, down 33% after the 2014 ruble crisis. **EU**: grew steadily from 6,081 to 7,283 | Forecast the two markets separately. EU uses a linear trend: **7,469**. RU uses a damped continuation of the decline: **1,975**. Total **9,444** |
| 7 | Russia buys a different mix | Heavyweights are 33–78% of Russian units but only 12–27% of EU units | Class shares are estimated **per market**. Russia's decline therefore lowers heavyweight demand automatically (720/SKU vs ~1,000 for the other classes) |
| 8 | Which SKU in a class wins cannot be predicted | Within a class, list price does not explain demand (corr −0.17 to +0.18). SKUs in a class still differ a lot (CV 0.3–0.4, e.g. 89 vs 645 units) | Split class demand evenly across its SKUs. Model the hit/dud spread with the empirical distribution from history (Monte Carlo) |
| 9 | Adding SKUs to a class adds class demand | Collections with 4–5 Midweights sold more Midweight in total | Class weight ∝ number of SKUs, then normalised to the total. This back-tested best |
| 10 | The two costs differ | Critical ratio Cs/(Cs+Co): **Light 0.80, Mid 0.75, Heavy 0.62** | Newsvendor: commit each SKU at its critical fractile, so Lightweights get the largest buffer above the mean |
| 11 | Capacity will bind | Capacity is announced below ~11.8k | Use a shadow price λ: every SKU sits at fractile (Cs − λ)/(Cs + Co), and units are removed where they cost the least |

### Capacity: what gets cut (counter-intuitive, a good slide)
Lightweights are cut **hardest**, even though they have the highest critical ratio. Their absolute shortfall cost is small (about €4 per unit, against €7–8 for Heavyweights). Once a shadow price λ is subtracted, their fractile falls fastest.

| Capacity | λ (€/unit) | Light/SKU | Mid/SKU | Heavy/SKU | Expected cost |
|---:|---:|---:|---:|---:|---:|
| none | 0 | ~1,275 | ~1,392 | ~802 | €9.2k |
| 10,000 | 1.28 | ~1,000 | ~1,198 | ~735 | €10.3k |
| 9,000 | 2.21 | ~845 | ~1,098 | ~692 | €12.1k |
| 8,000 | 2.91 | ~645 | ~1,025 | ~655 | €14.6k |

## Evidence: back-test with `score.py`
This is a rolling-origin back-test in the stable era. Each past collection is forecast using only the collections before it.

| Target | Naive (last mean/SKU) | Our point forecast | **Ours + newsvendor** |
|---|---:|---:|---:|
| L1372 | 14,432 | 11,038 | **10,396** |
| L1395 | 14,356 | 16,374 | 15,950 |
| L1418 | 14,074 | 8,302 | **7,597** |
| L1442 | 16,418 | 15,230 | **12,790** |
| L1467 | 15,342 | 11,757 | **9,730** |
| **Total** | 74,622 | 62,701 | **56,464 (−24%)** |

- Our model's one loss is L1395. That collection had 11 SKUs, 5 of them Midweight, which is unusual.
- Sensitivity check: changing the model settings (cannibalisation, RU damping, total σ) moves the total by only about ±5%.
- The RU-decline assumption **cannot** be back-tested, because the decline only appears in the last two collections. It is a judgement call and should be presented as one.

## Diagnosis on the day (after 20:05)
```bash
python3 model.py --diagnose season_actuals.csv --out commitment.csv
```
This splits the error into three levels:
1. **Market totals (EU, RU)**: partly anticipable.
2. **Weight-class mix**: partly anticipable, through Russia and the share of heavyweights.
3. **Within-class SKU hit/dud**: not anticipable from the order book.

In back-tests, level 3 accounts for most of the cost.

## Recommendations for XYZ
1. **Use early orders to re-plan.** About 25–30% of a collection's units arrive in the first month. Commit about 70% up front and re-order the rest at week 4–6 (two-stage production), which takes most of the hit/dud risk off the table.
2. Collect **SKU attributes** (colour, fit, fabric) and pre-season buyer feedback. Only these can predict which SKU in a class wins.
3. Track **Russia as a separate risk** (FX, sanctions) and review heavyweight volume every season.
4. **Fix master data**: list prices for the early collections are wrong, and so are the costs derived from them. Add quantity and deduplication checks to the order system (the `\N` lines).
5. Fewer SKUs per class concentrates demand and reduces hit/dud variance. Each extra SKU mostly cannibalises the others.

## Files
- `model.py`: the whole pipeline. `CAPACITY` is set in one place, or passed with `--capacity`. It also contains the back-test and the `--diagnose` option.
- `commitment_uncapped.csv`: the unconstrained commitment.
- `commitment.csv`: written by `--capacity N` on the day. This is the file to submit.
