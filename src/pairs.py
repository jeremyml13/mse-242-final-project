from itertools import combinations

import pandas as pd
from statsmodels.tsa.stattools import coint


def generate_pairs_from_clusters(cluster_assignments):
    pairs = []
    for _, members in cluster_assignments.groupby(cluster_assignments):
        tickers = sorted(members.index.tolist())
        pairs.extend(combinations(tickers, 2))
    return pairs


def rank_pairs_by_correlation(pairs, returns):
    records = []
    for ticker1, ticker2 in pairs:
        if ticker1 not in returns or ticker2 not in returns:
            continue
        corr = returns[ticker1].corr(returns[ticker2])
        records.append({"ticker1": ticker1, "ticker2": ticker2, "correlation": corr, "score": abs(corr)})
    columns = ["ticker1", "ticker2", "correlation", "score"]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records, columns=columns).sort_values("score", ascending=False).reset_index(drop=True)


def rank_pairs_by_cointegration(pairs, prices):
    records = []
    for ticker1, ticker2 in pairs:
        if ticker1 not in prices or ticker2 not in prices:
            continue
        aligned = prices[[ticker1, ticker2]].dropna()
        if len(aligned) < 100:
            continue
        try:
            stat, pvalue, _ = coint(aligned[ticker1], aligned[ticker2])
        except Exception:
            continue
        records.append({"ticker1": ticker1, "ticker2": ticker2, "coint_stat": stat, "pvalue": pvalue, "score": -pvalue})
    columns = ["ticker1", "ticker2", "coint_stat", "pvalue", "score"]
    if not records:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(records, columns=columns).sort_values("pvalue", ascending=True).reset_index(drop=True)


def select_top_pairs(ranked_pairs, max_pairs):
    if ranked_pairs.empty:
        return []
    top = ranked_pairs.head(max_pairs)
    return list(top[["ticker1", "ticker2"]].itertuples(index=False, name=None))


def all_universe_pairs(tickers):
    return list(combinations(sorted(tickers), 2))


def available_manual_pairs(manual_pairs, prices):
    cols = set(prices.columns)
    return [(a, b) for a, b in manual_pairs if a in cols and b in cols]
