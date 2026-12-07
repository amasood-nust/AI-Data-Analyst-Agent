"""Six safe, predefined analytical tools for the single CrewAI agent."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from crewai.tools import tool


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str, indent=2)


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lookup = {str(c).lower(): str(c) for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    for col in df.columns:
        low = str(col).lower()
        if any(candidate.lower() in low for candidate in candidates):
            return str(col)
    return None


def build_analysis_tools(df: pd.DataFrame, artifacts: dict[str, Any]) -> list:
    """
    Build tools bound to the currently active DataFrame.
    Each tool calls only predefined Pandas/NumPy operations; no generated code
    is executed. The shared artifacts dictionary is used by Streamlit to render
    charts produced during this exact question.
    """
    data = df.copy()

    @tool("Dataset Information Tool")
    def dataset_information(question: str) -> str:
        """Inspect the active dataset. Use for dimensions, columns, data types,
        sample rows, missing values, duplicates and numerical summaries.
        The question describes what information is needed."""
        artifacts["tool_calls"].append("Dataset Information Tool")
        numeric = data.select_dtypes(include=np.number)
        result = {
            "shape": {"rows": int(data.shape[0]), "columns": int(data.shape[1])},
            "columns": [str(c) for c in data.columns],
            "data_types": {str(k): str(v) for k, v in data.dtypes.items()},
            "missing_values": {str(k): int(v) for k, v in data.isna().sum().items()},
            "duplicate_rows": int(data.duplicated().sum()),
            "sample_records": data.head(5).to_dict(orient="records"),
            "numeric_summary": numeric.describe().round(2).replace(
                {np.nan: None}
            ).to_dict(),
            "requested_focus": question,
        }
        return _json(result)

    @tool("Statistical Analysis Tool")
    def statistical_analysis(question: str) -> str:
        """Calculate descriptive statistics, sum, mean, median, minimum,
        maximum, standard deviation, correlations or grouped statistics.
        State the column names or grouping requested in the question."""
        artifacts["tool_calls"].append("Statistical Analysis Tool")
        numeric_cols = list(data.select_dtypes(include=np.number).columns)
        if not numeric_cols:
            return "No numerical columns are available for statistical analysis."

        q = question.lower()
        selected = [c for c in numeric_cols if str(c).lower() in q]
        if not selected:
            selected = numeric_cols

        result: dict[str, Any] = {"columns_analyzed": [str(c) for c in selected]}
        result["descriptive_statistics"] = (
            data[selected].describe().round(3).replace({np.nan: None}).to_dict()
        )
        result["statistics"] = {}
        for col in selected:
            series = pd.to_numeric(data[col], errors="coerce").dropna()
            if len(series):
                result["statistics"][str(col)] = {
                    "sum": float(series.sum()),
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "std": float(series.std()) if len(series) > 1 else 0.0,
                    "count": int(series.count()),
                }

        if len(numeric_cols) > 1:
            result["correlations"] = (
                data[numeric_cols].corr(numeric_only=True).round(3)
                .replace({np.nan: None}).to_dict()
            )

        # If the user asks for grouped statistics, select a matching text column.
        group_col = _find_column(data, (
            "city", "region", "category", "product", "sales_channel",
            "payment_method", "channel"
        ))
        if group_col and any(word in q for word in ("group", "by ", "compare", "per ")):
            result["grouped_means"] = (
                data.groupby(group_col, dropna=False)[selected]
                .mean(numeric_only=True).round(2).reset_index()
                .head(30).to_dict(orient="records")
            )
            result["grouped_by"] = group_col
        return _json(result)

    @tool("Sales Analysis Tool")
    def sales_analysis(question: str) -> str:
        """Analyze sales data: total revenue, units, average order value,
        best products/categories/cities/regions/channels/payment methods,
        and monthly revenue. Uses actual available columns."""
        artifacts["tool_calls"].append("Sales Analysis Tool")
        revenue_col = _find_column(data, ("Revenue_PKR", "Revenue", "Sales", "Amount", "Total"))
        quantity_col = _find_column(data, ("Quantity", "Units", "Qty"))
        date_col = _find_column(data, ("Order_Date", "Date", "Transaction_Date"))
        product_col = _find_column(data, ("Product", "Item", "Product_Name"))
        result: dict[str, Any] = {"requested_analysis": question}

        if revenue_col:
            revenue = pd.to_numeric(data[revenue_col], errors="coerce")
            result["total_revenue"] = float(revenue.sum())
            result["average_transaction_revenue"] = float(revenue.mean())
            result["median_transaction_revenue"] = float(revenue.median())
            result["revenue_column"] = revenue_col
            for label, candidates in {
                "revenue_by_product": ("Product", "Item", "Product_Name"),
                "revenue_by_category": ("Category",),
                "revenue_by_city": ("City",),
                "revenue_by_region": ("Region",),
                "revenue_by_sales_channel": ("Sales_Channel", "Channel"),
                "revenue_by_payment_method": ("Payment_Method",),
            }.items():
                col = _find_column(data, candidates)
                if col:
                    grouped = (data.assign(_revenue=revenue)
                               .groupby(col, dropna=False)["_revenue"]
                               .sum().sort_values(ascending=False).head(15))
                    result[label] = [
                        {"name": str(k), "revenue": float(v)}
                        for k, v in grouped.items()
                    ]
            if product_col:
                result["highest_revenue_product"] = (
                    data.assign(_revenue=revenue)
                    .groupby(product_col)["_revenue"].sum()
                    .sort_values(ascending=False).head(1).to_dict()
                )
        else:
            result["revenue_note"] = (
                "No recognizable revenue/sales/amount column was found."
            )

        if quantity_col:
            qty = pd.to_numeric(data[quantity_col], errors="coerce")
            result["total_quantity_sold"] = float(qty.sum())
            result["average_quantity_per_transaction"] = float(qty.mean())

        if date_col and revenue_col:
            dates = pd.to_datetime(data[date_col], errors="coerce")
            monthly = (data.assign(_month=dates.dt.to_period("M").astype(str),
                                   _revenue=pd.to_numeric(data[revenue_col], errors="coerce"))
                       .dropna(subset=["_month"])
                       .groupby("_month")["_revenue"].sum().sort_index())
            result["monthly_revenue"] = [
                {"month": str(k), "revenue": float(v)}
                for k, v in monthly.items()
            ]
        return _json(result)

    @tool("Data Filtering Tool")
    def data_filtering(filter_request: str) -> str:
        """Filter rows using safe equality conditions. Supply JSON such as
        {"City":"Lahore","Category":"Electronics"} or semicolon-separated
        conditions such as City=Lahore; Category=Electronics. Only exact
        column names and equality matching are supported."""
        artifacts["tool_calls"].append("Data Filtering Tool")
        conditions: dict[str, Any] = {}
        try:
            parsed = json.loads(filter_request)
            if isinstance(parsed, dict):
                conditions = parsed
        except Exception:
            for part in filter_request.split(";"):
                if "=" in part:
                    key, value = part.split("=", 1)
                    conditions[key.strip()] = value.strip().strip('"').strip("'")

        if not conditions:
            return ("No valid filters supplied. Use JSON with exact column names, "
                    "for example {\"City\":\"Lahore\"}.")
        filtered = data.copy()
        applied = []
        for col, value in conditions.items():
            if col not in filtered.columns:
                return f"Unknown column '{col}'. Available columns: {list(data.columns)}"
            if str(value).lower() in ("missing", "null", "nan"):
                filtered = filtered[filtered[col].isna()]
            else:
                filtered = filtered[
                    filtered[col].astype(str).str.casefold() == str(value).casefold()
                ]
            applied.append({str(col): str(value)})
        return _json({
            "filters_applied": applied,
            "matching_rows": int(len(filtered)),
            "sample_matching_records": filtered.head(20).to_dict(orient="records"),
            "numeric_summary": (
                filtered.select_dtypes(include=np.number).describe()
                .round(2).replace({np.nan: None}).to_dict()
            ),
        })

    @tool("Data Quality Analysis Tool")
    def data_quality_analysis(question: str) -> str:
        """Check missing values, duplicate rows and IDs, invalid date values,
        negative quantities/prices/revenue, and revenue calculation anomalies.
        Report issues only; never change the source data."""
        artifacts["tool_calls"].append("Data Quality Analysis Tool")
        result: dict[str, Any] = {
            "row_count": int(len(data)),
            "duplicate_full_rows": int(data.duplicated().sum()),
            "missing_values": {
                str(k): int(v) for k, v in data.isna().sum().items() if v
            },
            "negative_values": {},
            "invalid_dates": {},
            "potential_revenue_mismatches": [],
            "note": "This tool reports issues only; it does not modify the dataset.",
        }
        for candidates, label in [
            (("Quantity", "Units", "Qty"), "quantity"),
            (("Unit_Price_PKR", "Unit_Price", "Price"), "unit_price"),
            (("Revenue_PKR", "Revenue", "Sales", "Amount"), "revenue"),
        ]:
            col = _find_column(data, candidates)
            if col:
                numeric = pd.to_numeric(data[col], errors="coerce")
                result["negative_values"][label] = int((numeric < 0).sum())

        for col in data.columns:
            if "date" in str(col).lower():
                parsed = pd.to_datetime(data[col], errors="coerce")
                result["invalid_dates"][str(col)] = int(
                    (parsed.isna() & data[col].notna()).sum()
                )

        order_id_col = _find_column(data, ("Order_ID", "Transaction_ID", "ID"))
        if order_id_col:
            result["duplicate_identifiers"] = int(
                data[order_id_col].duplicated(keep=False).sum()
            )

        qty_col = _find_column(data, ("Quantity", "Units", "Qty"))
        price_col = _find_column(data, ("Unit_Price_PKR", "Unit_Price", "Price"))
        discount_col = _find_column(data, ("Discount_Percent", "Discount"))
        revenue_col = _find_column(data, ("Revenue_PKR", "Revenue", "Sales", "Amount"))
        if qty_col and price_col and revenue_col:
            expected = (
                pd.to_numeric(data[qty_col], errors="coerce")
                * pd.to_numeric(data[price_col], errors="coerce")
            )
            valid_rows = expected.notna()
            if discount_col:
                discount = pd.to_numeric(data[discount_col], errors="coerce")
                # Missing discount is unknown, not zero. Exclude such rows from
                # arithmetic validation and report how many could not be checked.
                valid_rows &= discount.notna()
                expected = expected * (1 - discount.fillna(0) / 100)
                result["rows_excluded_from_revenue_check_missing_discount"] = int(
                    discount.isna().sum()
                )
            actual = pd.to_numeric(data[revenue_col], errors="coerce")
            valid_rows &= actual.notna()
            mismatch = valid_rows & ((expected - actual).abs() > 0.02)
            result["revenue_rows_checked"] = int(valid_rows.sum())
            result["potential_revenue_mismatch_count"] = int(mismatch.sum())
            result["potential_revenue_mismatches"] = (
                data.loc[mismatch].head(10).to_dict(orient="records")
            )
        return _json(result)

    @tool("Visualization Tool")
    def visualization_tool(chart_request: str) -> str:
        """Prepare chart data from the actual dataset for Streamlit/Plotly.
        Requests may ask for monthly revenue, revenue by product/category/city/
        region/channel/payment method, histograms or scatter plots. Do not
        invent values; return chart data derived from the active DataFrame."""
        artifacts["tool_calls"].append("Visualization Tool")
        q = chart_request.lower()
        revenue_col = _find_column(data, ("Revenue_PKR", "Revenue", "Sales", "Amount"))
        date_col = _find_column(data, ("Order_Date", "Date", "Transaction_Date"))
        if any(x in q for x in ("monthly", "trend", "over time")) and revenue_col and date_col:
            dates = pd.to_datetime(data[date_col], errors="coerce")
            grouped = (data.assign(_month=dates.dt.to_period("M").astype(str),
                                   _value=pd.to_numeric(data[revenue_col], errors="coerce"))
                       .dropna(subset=["_month"])
                       .groupby("_month")["_value"].sum().sort_index())
            chart = {"type": "line", "title": "Monthly Revenue Trend",
                     "x": grouped.index.tolist(), "y": grouped.astype(float).tolist(),
                     "x_label": "Month", "y_label": revenue_col}
        elif any(x in q for x in ("histogram", "distribution")):
            numeric = data.select_dtypes(include=np.number)
            col = _find_column(data, ("Revenue_PKR", "Revenue", "Quantity")) or (
                str(numeric.columns[0]) if len(numeric.columns) else None
            )
            if not col:
                return "No numeric column is available for a histogram."
            vals = pd.to_numeric(data[col], errors="coerce").dropna()
            chart = {"type": "histogram", "title": f"Distribution of {col}",
                     "x": vals.astype(float).tolist(), "x_label": col}
        else:
            preferred = [
                (("category",), "Category Revenue"),
                (("product",), "Product Revenue"),
                (("city",), "City Revenue"),
                (("region",), "Region Revenue"),
                (("sales_channel", "channel"), "Sales by Channel"),
                (("payment_method",), "Sales by Payment Method"),
            ]
            group_col = None
            title = "Revenue by Category"
            for candidates, candidate_title in preferred:
                found = _find_column(data, candidates)
                if found and any(term in q for term in candidates):
                    group_col, title = found, candidate_title
                    break
            if not group_col:
                group_col = _find_column(data, ("Category", "Product", "City", "Region"))
            if not group_col:
                return "No suitable categorical column is available for a bar chart."
            value_col = revenue_col or _find_column(data, ("Quantity", "Units"))
            if not value_col:
                return "No numeric measure (revenue or quantity) is available to chart."
            grouped = (data.groupby(group_col, dropna=False)[value_col]
                       .sum(numeric_only=True).sort_values(ascending=False).head(20))
            chart = {"type": "bar", "title": title,
                     "x": [str(x) for x in grouped.index],
                     "y": [float(x) for x in grouped.values],
                     "x_label": group_col, "y_label": value_col}

        artifacts["charts"].append(chart)
        return _json(chart)

    return [
        dataset_information,
        statistical_analysis,
        sales_analysis,
        data_filtering,
        data_quality_analysis,
        visualization_tool,
    ]
