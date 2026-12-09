import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from google.adk.tools import ToolContext
from google.genai import types

os.makedirs("uploads", exist_ok=True)
os.makedirs("charts", exist_ok=True)


def save_uploaded_csv(callback_context, llm_request):
    """Saves an uploaded CSV to disk before the model sees it."""
    for content in llm_request.contents or []:
        for i, part in enumerate(content.parts or []):
            blob = part.inline_data
            if blob and blob.data:
                path = os.path.join("uploads", os.path.basename(blob.display_name or "uploaded.csv"))
                with open(path, "wb") as f:
                    f.write(blob.data)
                callback_context.state["csv_path"] = path
                content.parts[i] = types.Part(text=f"[CSV uploaded and saved as {path}]")


def load_data(tool_context: ToolContext) -> pd.DataFrame:
    path = tool_context.state.get("csv_path", "")
    if not os.path.exists(path):
        raise FileNotFoundError("No CSV uploaded yet.")
    df = pd.read_csv(path)
    for col in df.columns:
        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df


def profile_data(tool_context: ToolContext) -> dict:
    """Describes the uploaded CSV: size, columns, types, missing values, preview."""
    try:
        df = load_data(tool_context)
    except Exception as e:
        return {"status": "error", "message": str(e)}
    return {
        "status": "success",
        "rows": len(df),
        "columns": {c: str(t) for c, t in df.dtypes.items()},
        "missing": df.isna().sum().to_dict(),
        "preview": df.head(5).astype(str).to_dict("records"),
    }


def aggregate(group_by: str, value_column: str, agg: str, tool_context: ToolContext) -> dict:
    """Computes a statistic per group.

    Args:
        group_by: Column to group by, e.g. "region".
        value_column: Numeric column, e.g. "revenue".
        agg: One of sum, mean, count, min, max, median.
    """
    try:
        df = load_data(tool_context)
        result = df.groupby(group_by)[value_column].agg(agg).sort_values(ascending=False)
        return {"status": "success", "result": result.round(2).head(15).to_dict()}
    except Exception as e:
        return {"status": "error", "message": str(e)}


async def make_chart(chart_type: str, x_column: str, tool_context: ToolContext,
                     y_column: str = "", agg: str = "sum") -> dict:
    """Draws a labeled chart and saves it.

    Args:
        chart_type: bar, line, pie, hist or scatter.
        x_column: Column for the x axis (or the values for hist).
        y_column: Column for the y axis. Leave empty to count rows.
        agg: sum, mean, count, min, max or median (for bar, line, pie).
    """
    try:
        df = load_data(tool_context)
        fig, ax = plt.subplots(figsize=(9, 5.5))

        if chart_type == "hist":
            ax.hist(df[x_column].dropna(), bins=20, edgecolor="white")
            ax.set_xlabel(x_column)
            ax.set_ylabel("Frequency")
            title = f"Distribution of {x_column}"

        elif chart_type == "scatter":
            ax.scatter(df[x_column], df[y_column], alpha=0.7)
            ax.set_xlabel(x_column)
            ax.set_ylabel(y_column)
            title = f"{y_column} vs {x_column}"

        else:  # bar, line, pie
            if y_column:
                data = df.groupby(x_column)[y_column].agg(agg)
                label = f"{agg.title()} of {y_column}"
            else:
                data = df.groupby(x_column).size()
                label = "Count"
            if chart_type == "line":
                data = data.sort_index()
                ax.plot(data.index, data.values, marker="o")
            elif chart_type == "pie":
                data = data.sort_values(ascending=False).head(8)
                ax.pie(data.values, labels=data.index.astype(str), autopct="%1.1f%%")
            else:
                data = data.sort_values(ascending=False).head(15)
                ax.bar_label(ax.bar(data.index.astype(str), data.values), fontsize=8)
            if chart_type != "pie":
                ax.set_xlabel(x_column)
                ax.set_ylabel(label)
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
            title = f"{label} by {x_column}"

        ax.set_title(title, fontweight="bold")
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
    except Exception as e:
        plt.close("all")
        return {"status": "error", "message": str(e)}

    name = f"{chart_type}_{x_column}_{y_column or 'count'}.png".replace(" ", "_")
    png = buf.getvalue()
    with open(os.path.join("charts", name), "wb") as f:
        f.write(png)
    await tool_context.save_artifact(name, types.Part.from_bytes(data=png, mime_type="image/png"))
    return {"status": "success", "file": f"charts/{name}"}
async def clean_csv(tool_context: ToolContext) -> dict:
    """Cleans the uploaded CSV and saves a downloadable copy.
    Removes empty rows, duplicate rows and extra spaces in text columns."""
    try:
        df = load_data(tool_context)
        rows_before = len(df)
        df = df.dropna(how="all")
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].str.strip()
        df = df.drop_duplicates()

        name = "cleaned_" + os.path.basename(tool_context.state["csv_path"])
        os.makedirs("cleaned", exist_ok=True)
        data = df.to_csv(index=False).encode("utf-8")
        with open(os.path.join("cleaned", name), "wb") as f:
            f.write(data)
        await tool_context.save_artifact(name, types.Part.from_bytes(data=data, mime_type="text/csv"))
        return {"status": "success", "file": f"cleaned/{name}",
                "rows_before": rows_before, "rows_after": len(df)}
    except Exception as e:
        return {"status": "error", "message": str(e)}