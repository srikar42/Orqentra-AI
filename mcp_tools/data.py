"""Bounded dataframe operations. The model selects fields, never expressions."""

import base64
import io
import json
from typing import Any, Literal

from mcp_tools.files import path

Chart = Literal["bar", "line", "histogram", "scatter", "box", "heatmap", "pie"]
Op = Literal["sum", "mean", "min", "max", "count", "median"]


def frame(name: str):
    import pandas as pd

    p = path(name, "data")
    if p.suffix.lower() == ".csv":
        import csv

        with p.open(encoding="utf-8-sig", newline="") as f:
            if len(next(csv.reader(f))) > 60:
                raise ValueError("Too many columns")
        df = pd.read_csv(p, nrows=20001, index_col=False)
    else:
        df = pd.read_excel(p, nrows=20001)
    if df.empty or len(df) > 20000 or df.shape[1] > 60:
        raise ValueError("Use 1–20000 rows and up to 60 columns")
    df.columns = df.columns.map(str)
    if not df.columns.is_unique or any(len(k) > 100 for k in df):
        raise ValueError("Invalid headers")
    return df.replace([float("inf"), float("-inf")], float("nan"))


def calculate_statistics(
    name: str, column: str, op: Op, group: str = ""
) -> dict[str, Any]:
    """Aggregate one column, optionally by category."""
    d = frame(name)
    if group:
        a = d.groupby(group, dropna=False)[column].agg(op).sort_values(ascending=False)
        return dict(groups=len(a), top=json.loads(a.head(40).to_json()))
    return dict(value=json.loads(d[[column]].agg(op).to_json()))


def detect_missing_values(name: str) -> dict[str, Any]:
    """Count nulls per column."""
    return frame(name).isna().sum().to_dict()


def trends(d, numeric: list[str]) -> dict:
    """Sum additive measures by period in first-seen order, without assuming dates."""
    period = next(
        (k for k in d if k.lower() in ("month", "year", "quarter", "date", "week")),
        None,
    )
    measures = [
        k
        for k in numeric
        if k.lower()
        in ("revenue", "orders", "sales", "units", "profit", "quantity", "cost")
    ]
    if not period or not measures:
        return {}
    totals = d.groupby(period, sort=False)[measures].sum(min_count=1)
    if not 2 <= len(totals) <= 60:
        return {}
    return dict(period=period, totals=json.loads(totals.to_json()))


def revenue_summary(d, numeric: list[str]) -> dict:
    """Report only observed revenue, using complete pairs for correlation."""
    fields = {k.lower(): k for k in d}
    revenue, orders = fields.get("revenue"), fields.get("orders")
    if revenue not in numeric or not d[revenue].notna().any():
        return {}
    out = dict(total=d[revenue].sum().item(), regions={})
    if "region" in fields:
        groups = (
            d.groupby(fields["region"], dropna=False)[revenue].sum(min_count=1).dropna()
        )
        if len(groups) <= 20:
            out["regions"] = json.loads(groups.to_json())
    if orders in numeric:
        paired = d[[revenue, orders]].dropna()
        if len(paired) >= 3 and paired.nunique().min() > 1:
            out.update(
                pairs=len(paired),
                correlation=float(paired[revenue].corr(paired[orders])),
            )
    return out


def analyze_dataset(name: str) -> dict[str, Any]:
    """Profile a CSV or the first sheet of an Excel file."""
    d = frame(name)
    n = d.select_dtypes("number")
    lo, hi = n.quantile(0.25), n.quantile(0.75)
    spread = (hi - lo) * 1.5
    out = ((n < lo - spread) | (n > hi + spread)).sum()
    return dict(
        rows=len(d),
        columns=len(d.columns),
        types=d.dtypes.astype(str).to_dict(),
        numeric=list(n),
        trends=trends(d, list(n)),
        revenue_summary=revenue_summary(d, list(n)),
        duplicates=int(d.duplicated().sum()),
        outliers=out.to_dict(),
        missing=d.isna().sum().to_dict(),
        statistics=json.loads(d.describe(include="all").round(3).to_json()),
        correlation=json.loads(n.iloc[:, :12].corr().round(3).to_json()),
        preview=json.loads(d.head(5).to_json(orient="records")),
    )


def generate_chart(name: str, kind: Chart, x: str = "", y: str = "") -> dict[str, Any]:
    """Build a Plotly chart or a static annotated correlation heatmap."""
    import numpy as np
    import plotly.express as px

    d = frame(name)
    n = list(d.select_dtypes("number"))
    if kind == "heatmap":
        import seaborn as sns
        from matplotlib.figure import Figure

        if len(n) < 2:
            raise ValueError("Two numeric columns needed")
        fig = Figure(figsize=(9, 7), layout="constrained")
        sns.heatmap(
            d[n[:10]].corr(),
            annot=True,
            fmt=".2f",
            vmin=-1,
            vmax=1,
            cmap="BrBG",
            ax=fig.subplots(),
        )
        b = io.BytesIO()
        fig.savefig(b, format="png")
        return dict(png=base64.b64encode(b.getvalue()).decode())
    if kind in ("bar", "pie"):
        x = x or next(
            (k for k in d if k not in n and d[k].nunique() <= 30), d.columns[0]
        )
        if not y:
            y = next((k for k in n if k != x), "")
        if y and y not in n:
            raise ValueError("Use a numeric measure")
        a = d.groupby(x)[y].sum() if y else d.groupby(x).size()
        a = a.sort_values(ascending=False)
        if kind == "pie" and (len(a) > 8 or a.min() < 0 or a.sum() <= 0):
            raise ValueError("Pie needs up to eight nonnegative groups")
        a = a.head(20)
        title = f"{'Sum of ' + y if y else 'Count'} by {x} • top {len(a)}"
        fig = (
            px.bar(
                x=a.index.astype(str).tolist(),
                y=a.tolist(),
                title=title,
                labels={"x": x, "y": y or "Count"},
            )
            if kind == "bar"
            else px.pie(
                names=a.index.astype(str).tolist(), values=a.tolist(), title=title
            )
        )
    else:
        if not n:
            raise ValueError("Numeric column needed")
        size = len(d)
        sampled = size > 2000 and not (
            kind == "line"
            and (periods := trends(d, n))
            and (not x or x == periods["period"])
            and (not y or y in periods["totals"])
        )
        if sampled:
            d = d.iloc[np.linspace(0, size - 1, 2000, dtype=int)]
        if kind == "histogram":
            fig = px.histogram(d, x=x or n[0])
        elif kind == "box":
            fig = px.box(d, y=y or x or n[0])
        elif kind == "line":
            series = trends(d, n)
            if (
                series
                and (not x or x == series["period"])
                and (not y or y in series["totals"])
            ):
                x = series["period"]
                y = y or next(iter(series["totals"]))
                fig = px.line(
                    d.groupby(x, sort=False)[y].sum(min_count=1).reset_index(),
                    x=x,
                    y=y,
                    markers=True,
                    title=f"Total {y} by {x} · file order",
                )
            else:
                fig = px.line(d, x=x or d.index, y=y or n[0])
        else:
            fig = px.scatter(d, x=x or n[0], y=y or n[1])
        if sampled:
            fig.update_layout(title="2,000 evenly spaced rows")
    fig.update_layout(
        template="plotly_white",
        colorway=[
            "#08776C",
            "#F69952",
            "#5063B4",
            "#76C4AC",
            "#BC6878",
            "#D3B946",
            "#8472BF",
            "#85AEE0",
        ],
    )
    return dict(plot=json.loads(fig.to_json()))
