"""Production data cleaning and feature-enrichment pipeline for smartphone catalogs.

Reads `data/mobiles.csv` with encoding fallback, parses semi-structured specification
strings into typed numeric columns, applies outlier and domain sanity bounds,
computes stage-by-stage retention metrics, and writes `data/cleaned_mobiles.csv`
preserving the exact 9-column schema required by `train_model.py` and `app.py`.

Optionally exports an enriched catalog (`--enriched-output`) with parsed processor
vendors, camera sensor counts, foldable flags, price tiers, and normalized regional
prices for multi-market analytics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_INPUT = PROJECT_ROOT / "data" / "mobiles.csv"
DEFAULT_CLEAN_OUTPUT = PROJECT_ROOT / "data" / "cleaned_mobiles.csv"
DEFAULT_ENRICHED_OUTPUT = PROJECT_ROOT / "data" / "enriched_mobiles.csv"

CORE_OUTPUT_COLUMNS = [
    "Company",
    "Weight_g",
    "RAM_GB",
    "Front_Camera_MP",
    "Back_Camera_MP",
    "Battery_mAh",
    "Screen_Size_in",
    "Launched_Year",
    "Price_USD",
]

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

BRAND_ALIAS_MAP = {
    "poco": "POCO",
    "iqoo": "iQOO",
    "oneplus": "OnePlus",
    "realme": "Realme",
    "xiaomi": "Xiaomi",
    "samsung": "Samsung",
    "apple": "Apple",
    "google": "Google",
    "huawei": "Huawei",
    "honor": "Honor",
    "infinix": "Infinix",
    "tecno": "Tecno",
    "oppo": "Oppo",
    "vivo": "Vivo",
    "motorola": "Motorola",
    "nokia": "Nokia",
    "sony": "Sony",
    "lenovo": "Lenovo",
}

REGIONAL_PRICE_COLUMNS = {
    "Price_PKR": "Launched Price (Pakistan)",
    "Price_INR": "Launched Price (India)",
    "Price_CNY": "Launched Price (China)",
    "Price_USD": "Launched Price (USA)",
    "Price_AED": "Launched Price (Dubai)",
}

REGIONAL_FX_TO_USD = {
    "Price_PKR": 278.0,
    "Price_INR": 83.5,
    "Price_CNY": 7.25,
    "Price_USD": 1.0,
    "Price_AED": 3.67,
}

PROCESSOR_VENDOR_RULES = (
    ("Apple", ("a1", "a13", "a14", "a15", "a16", "a17", "a18", "bionic", "apple")),
    ("Qualcomm Snapdragon", ("snapdragon", "qualcomm", "sm8", "sm7", "sm6")),
    ("MediaTek", ("dimensity", "helio", "mediatek", "mt6")),
    ("Samsung Exynos", ("exynos",)),
    ("Google Tensor", ("tensor",)),
    ("Huawei Kirin", ("kirin",)),
    ("Unisoc", ("unisoc", "spreadtrum", "tiger")),
)

PRICE_TIER_THRESHOLDS = (
    ("Ultra-Flagship", 1100.0),
    ("Flagship", 750.0),
    ("Upper-Midrange", 450.0),
    ("Midrange", 250.0),
    ("Budget", 0.0),
)


@dataclass
class CleaningConfig:
    """Runtime parameters controlling parsing, filtering, and export targets."""

    input_path: Path = DEFAULT_RAW_INPUT
    output_path: Path = DEFAULT_CLEAN_OUTPUT
    enriched_output_path: Path | None = None
    min_price_usd: float = 50.0
    max_price_usd: float = 3500.0
    canonicalize_brand_case: bool = False
    drop_exact_duplicates: bool = False
    dry_run: bool = False


@dataclass
class StageMetric:
    """Row count telemetry recorded after each pipeline stage."""

    stage: str
    rows_before: int
    rows_after: int
    rows_dropped: int
    retention_pct: float
    notes: str = ""


@dataclass
class CleaningReport:
    """Complete execution telemetry produced by `SmartphoneCleaningPipeline`."""

    input_path: str
    output_path: str
    encoding_used: str
    raw_rows: int
    final_rows: int
    overall_retention_pct: float
    stages: list[StageMetric] = field(default_factory=list)
    column_nulls_before_drop: dict[str, int] = field(default_factory=dict)
    brand_counts: dict[str, int] = field(default_factory=dict)
    price_tier_counts: dict[str, int] = field(default_factory=dict)


def extract_number(value: Any) -> float | None:
    """Remove commas and pull out the first numeric token (int or float)."""
    if pd.isna(value):
        return None
    cleaned = str(value).replace(",", "").strip()
    match = NUMBER_RE.search(cleaned)
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def extract_all_numbers(value: Any) -> list[float]:
    """Extract all numeric values present in multi-camera or foldable screen strings."""
    if pd.isna(value):
        return []
    cleaned = str(value).replace(",", "")
    numbers: list[float] = []
    for match in NUMBER_RE.findall(cleaned):
        try:
            numbers.append(float(match))
        except ValueError:
            continue
    return numbers


def parse_camera_metadata(camera_str: Any) -> tuple[float | None, int, float | None]:
    """Return `(primary_mp, lens_count, total_mp)` from a raw camera field."""
    nums = extract_all_numbers(camera_str)
    if not nums:
        return None, 0, None
    primary = nums[0]
    total = round(sum(nums), 2)
    return primary, len(nums), total


def parse_screen_metadata(screen_str: Any) -> tuple[float | None, bool, float | None]:
    """Return `(primary_inches, is_foldable_dual_screen, secondary_inches)`."""
    nums = extract_all_numbers(screen_str)
    if not nums:
        return None, False, None
    text_lower = str(screen_str).lower()
    is_foldable = len(nums) > 1 or "unfolded" in text_lower or "cover" in text_lower
    secondary = nums[1] if len(nums) > 1 else None
    return nums[0], is_foldable, secondary


def classify_processor_vendor(processor_str: Any) -> str:
    """Map raw processor descriptions into canonical silicon vendor labels."""
    if pd.isna(processor_str):
        return "Unknown"
    lowered = str(processor_str).strip().lower()
    if not lowered:
        return "Unknown"
    for vendor, keywords in PROCESSOR_VENDOR_RULES:
        if any(kw in lowered for kw in keywords):
            return vendor
    return "Other"


def assign_price_tier(price_usd: float) -> str:
    """Classify a launch price into market positioning segments."""
    if pd.isna(price_usd):
        return "Unknown"
    for label, threshold in PRICE_TIER_THRESHOLDS:
        if float(price_usd) >= threshold:
            return label
    return "Budget"


def normalize_brand_label(raw_brand: Any, canonicalize: bool = False) -> str:
    """Strip surrounding whitespace and optionally unify brand casing variants."""
    if pd.isna(raw_brand):
        return ""
    stripped = str(raw_brand).strip()
    if not canonicalize:
        return stripped
    return BRAND_ALIAS_MAP.get(stripped.lower(), stripped)


class SmartphoneCleaningPipeline:
    """Stateful, auditable data-cleaning pipeline for smartphone specifications."""

    def __init__(self, config: CleaningConfig | None = None) -> None:
        self.config = config or CleaningConfig()
        self.encoding_used: str = "utf-8"
        self.raw_df: pd.DataFrame | None = None
        self.clean_df: pd.DataFrame | None = None
        self.enriched_df: pd.DataFrame | None = None
        self.stages: list[StageMetric] = []

    def _record_stage(
        self, stage: str, rows_before: int, rows_after: int, notes: str = ""
    ) -> None:
        dropped = max(0, rows_before - rows_after)
        retention = round((rows_after / max(rows_before, 1)) * 100.0, 2)
        self.stages.append(
            StageMetric(
                stage=stage,
                rows_before=rows_before,
                rows_after=rows_after,
                rows_dropped=dropped,
                retention_pct=retention,
                notes=notes,
            )
        )

    def load_raw(self) -> pd.DataFrame:
        """Load raw CSV with UTF-8/Latin-1 fallback."""
        path = self.config.input_path
        if not path.exists():
            raise FileNotFoundError(f"Raw dataset does not exist: {path}")

        for encoding in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
            try:
                frame = pd.read_csv(path, encoding=encoding)
                self.encoding_used = encoding
                self.raw_df = frame
                return frame
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError("utf-8", b"", 0, 1, f"Unable to decode CSV at {path}")

    def parse_core_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform raw string columns into the 9 typed ML training columns."""
        parsed = pd.DataFrame(index=df.index)
        parsed["Company"] = df["Company Name"].apply(
            lambda x: normalize_brand_label(x, self.config.canonicalize_brand_case)
        )
        parsed["Weight_g"] = df["Mobile Weight"].apply(extract_number)
        parsed["RAM_GB"] = df["RAM"].apply(extract_number)
        parsed["Front_Camera_MP"] = df["Front Camera"].apply(extract_number)
        parsed["Back_Camera_MP"] = df["Back Camera"].apply(extract_number)
        parsed["Battery_mAh"] = df["Battery Capacity"].apply(extract_number)
        parsed["Screen_Size_in"] = df["Screen Size"].apply(extract_number)
        parsed["Launched_Year"] = pd.to_numeric(df["Launched Year"], errors="coerce")
        parsed["Price_USD"] = df["Launched Price (USA)"].apply(extract_number)

        # Ensure blank company names become NaN so dropna handles them reliably
        parsed.loc[parsed["Company"] == "", "Company"] = np.nan
        return parsed

    def parse_enriched_columns(self, raw_df: pd.DataFrame, valid_index: pd.Index) -> pd.DataFrame:
        """Extract supplementary analytics fields aligned to cleaned rows."""
        sub = raw_df.loc[valid_index].copy()
        enriched = pd.DataFrame(index=valid_index)
        enriched["Model_Name"] = sub["Model Name"].astype(str).str.strip()
        enriched["Brand_Canonical"] = sub["Company Name"].apply(
            lambda x: normalize_brand_label(x, canonicalize=True)
        )
        enriched["Processor"] = sub["Processor"].fillna("Unknown").astype(str).str.strip()
        enriched["Processor_Vendor"] = sub["Processor"].apply(classify_processor_vendor)

        back_meta = sub["Back Camera"].apply(parse_camera_metadata)
        enriched["Back_Camera_Count"] = back_meta.apply(lambda item: item[1])
        enriched["Back_Camera_Total_MP"] = back_meta.apply(lambda item: item[2])

        screen_meta = sub["Screen Size"].apply(parse_screen_metadata)
        enriched["Is_Foldable"] = screen_meta.apply(lambda item: bool(item[1]))
        enriched["Secondary_Screen_in"] = screen_meta.apply(lambda item: item[2])

        for out_col, raw_col in REGIONAL_PRICE_COLUMNS.items():
            if raw_col in sub.columns:
                local_vals = sub[raw_col].apply(extract_number)
                if out_col != "Price_USD":
                    enriched[out_col] = local_vals
                fx = REGIONAL_FX_TO_USD[out_col]
                enriched[f"{out_col}_in_USD"] = (local_vals / fx).round(2)

        return enriched

    def validate_and_filter(self, parsed: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
        """Drop rows with missing parsed values, optional duplicates, and price outliers."""
        nulls_before = {col: int(parsed[col].isna().sum()) for col in parsed.columns}

        rows_start = len(parsed)
        non_null_df = parsed.dropna().copy()
        self._record_stage(
            "drop_unparseable_or_missing",
            rows_start,
            len(non_null_df),
            "Dropped rows missing any required specification or USA launch price",
        )

        working = non_null_df
        if self.config.drop_exact_duplicates:
            before_dedup = len(working)
            working = working.drop_duplicates().copy()
            self._record_stage(
                "drop_exact_duplicates",
                before_dedup,
                len(working),
                "Removed exact duplicate feature-price tuples",
            )

        before_price = len(working)
        lo = self.config.min_price_usd
        hi = self.config.max_price_usd
        filtered = working[(working["Price_USD"] >= lo) & (working["Price_USD"] <= hi)].copy()
        self._record_stage(
            "filter_price_outliers",
            before_price,
            len(filtered),
            f"Retained phones with ${lo:,.0f} <= Price_USD <= ${hi:,.0f}",
        )

        # Preserve integer Launch_Year cleanly where possible
        filtered["Launched_Year"] = filtered["Launched_Year"].astype(int)
        return filtered, nulls_before

    def run(self) -> tuple[pd.DataFrame, CleaningReport]:
        """Execute full cleaning pipeline and optionally persist outputs."""
        self.stages.clear()
        raw_df = self.load_raw()
        parsed_df = self.parse_core_columns(raw_df)
        clean_df, nulls_before = self.validate_and_filter(parsed_df)
        clean_df = clean_df[CORE_OUTPUT_COLUMNS]
        self.clean_df = clean_df

        enriched_part = self.parse_enriched_columns(raw_df, clean_df.index)
        enriched_full = pd.concat([clean_df, enriched_part], axis=1)
        enriched_full["Price_Tier"] = enriched_full["Price_USD"].apply(assign_price_tier)
        self.enriched_df = enriched_full

        if not self.config.dry_run:
            self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
            clean_df.to_csv(self.config.output_path, index=False)
            if self.config.enriched_output_path is not None:
                self.config.enriched_output_path.parent.mkdir(parents=True, exist_ok=True)
                enriched_full.to_csv(self.config.enriched_output_path, index=False)

        brand_counts = {
            str(k): int(v) for k, v in clean_df["Company"].value_counts().head(20).items()
        }
        tier_counts = {
            str(k): int(v) for k, v in enriched_full["Price_Tier"].value_counts().items()
        }

        report = CleaningReport(
            input_path=str(self.config.input_path),
            output_path=str(self.config.output_path),
            encoding_used=self.encoding_used,
            raw_rows=int(len(raw_df)),
            final_rows=int(len(clean_df)),
            overall_retention_pct=round((len(clean_df) / max(len(raw_df), 1)) * 100.0, 2),
            stages=list(self.stages),
            column_nulls_before_drop=nulls_before,
            brand_counts=brand_counts,
            price_tier_counts=tier_counts,
        )
        return clean_df, report

    def print_console_summary(self, clean_df: pd.DataFrame, report: CleaningReport) -> None:
        """Display clean diagnostic summary matching original script readability."""
        before_rows = report.raw_rows
        after_rows = report.final_rows
        action = "Dry-run validated" if self.config.dry_run else "Cleaned successfully!"
        print(
            f"{action} Kept {after_rows} out of {before_rows} rows "
            f"({report.overall_retention_pct}% retention, encoding={report.encoding_used})."
        )

        print("\n=== STAGE RETENTION SUMMARY ===")
        for stage in report.stages:
            print(
                f"  - {stage.stage:<30} {stage.rows_before:>4} -> {stage.rows_after:<4} "
                f"(dropped {stage.rows_dropped}, {stage.retention_pct}%)"
            )

        print("\n=== CLEANED DATA TYPES ===")
        print(clean_df.dtypes)

        print("\n=== PRICE TIER DISTRIBUTION ===")
        for tier, count in report.price_tier_counts.items():
            print(f"  {tier:<18} {count:>4} devices")

        print("\n=== FIRST 5 CLEANED ROWS ===")
        print(clean_df.head())

    def compute_hardware_ratios(self, enriched_df: pd.DataFrame) -> pd.DataFrame:
        """Compute non-destructive derived hardware efficiency ratios for enriched exports."""
        working = enriched_df.copy()
        safe_weight = working["Weight_g"].replace(0, np.nan)
        safe_price = working["Price_USD"].replace(0, np.nan)
        safe_front = working["Front_Camera_MP"].replace(0, np.nan)

        working["Battery_Density_mAh_per_g"] = (working["Battery_mAh"] / safe_weight).round(2)
        working["RAM_per_100_USD"] = ((working["RAM_GB"] / safe_price) * 100.0).round(3)
        working["Back_to_Front_Camera_Ratio"] = (
            working["Back_Camera_MP"] / safe_front
        ).round(2)
        working["Spec_Efficiency_Index"] = (
            (working["RAM_GB"] * 12.0 + working["Back_Camera_MP"] * 0.4 + working["Battery_mAh"] * 0.01)
            / safe_price
        ).round(3)
        return working

    def validate_numeric_sanity(self, clean_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Check cleaned numeric ranges against expected smartphone physical bounds."""
        physical_bounds = {
            "Weight_g": (90.0, 420.0),
            "RAM_GB": (1.0, 32.0),
            "Front_Camera_MP": (1.0, 100.0),
            "Back_Camera_MP": (2.0, 250.0),
            "Battery_mAh": (1200.0, 11000.0),
            "Screen_Size_in": (4.0, 8.5),
            "Launched_Year": (2014.0, 2026.0),
            "Price_USD": (self.config.min_price_usd, self.config.max_price_usd),
        }
        summary: dict[str, dict[str, Any]] = {}
        for col, (lo, hi) in physical_bounds.items():
            series = clean_df[col]
            out_of_bounds = int(((series < lo) | (series > hi)).sum())
            summary[col] = {
                "min": round(float(series.min()), 2),
                "median": round(float(series.median()), 2),
                "max": round(float(series.max()), 2),
                "expected_bounds": [lo, hi],
                "out_of_bounds_count": out_of_bounds,
            }
        return summary

    def format_markdown_summary(
        self, clean_df: pd.DataFrame, report: CleaningReport
    ) -> str:
        """Render stage metrics, sanity bounds, and tier counts as Markdown."""
        sanity = self.validate_numeric_sanity(clean_df)
        lines = [
            "# Smartphone Cleaning Pipeline Report",
            "",
            f"- **Input**: `{report.input_path}` (encoding `{report.encoding_used}`)",
            f"- **Output**: `{report.output_path}`",
            f"- **Retained Rows**: {report.final_rows} / {report.raw_rows} ({report.overall_retention_pct}%)",
            "",
            "## Stage Breakdown",
            "| Stage | Before | After | Dropped | Retention | Notes |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for stg in report.stages:
            lines.append(
                f"| `{stg.stage}` | {stg.rows_before} | {stg.rows_after} | "
                f"{stg.rows_dropped} | {stg.retention_pct}% | {stg.notes} |"
            )

        lines.extend(
            [
                "",
                "## Numeric Sanity Checks",
                "| Feature | Min | Median | Max | Expected Range | Out of Bounds |",
                "|---|---:|---:|---:|---|---:|",
            ]
        )
        for col, stats in sanity.items():
            lo, hi = stats["expected_bounds"]
            lines.append(
                f"| `{col}` | {stats['min']} | {stats['median']} | {stats['max']} | "
                f"[{lo}, {hi}] | {stats['out_of_bounds_count']} |"
            )
        return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the smartphone cleaning pipeline."""
    parser = argparse.ArgumentParser(
        description="Clean raw smartphone specs into typed ML-ready CSV data."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_INPUT, help="Raw input CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_OUTPUT, help="Clean CSV output")
    parser.add_argument(
        "--enriched-output",
        type=Path,
        default=None,
        help="Optional enriched catalog CSV path (includes Model Name, Processor, 5-country prices)",
    )
    parser.add_argument("--min-price", type=float, default=50.0, help="Minimum USD price bound")
    parser.add_argument("--max-price", type=float, default=3500.0, help="Maximum USD price bound")
    parser.add_argument(
        "--canonicalize-brands",
        action="store_true",
        help="Merge brand casing variants such as Poco -> POCO",
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        help="Drop exact duplicate cleaned rows",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run checks without writing files")
    parser.add_argument("--report-json", type=Path, default=None, help="Save JSON telemetry report")
    parser.add_argument(
        "--report-markdown",
        type=Path,
        default=None,
        help="Save Markdown cleaning summary report",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for cleaning smartphone data."""
    args = parse_args()
    config = CleaningConfig(
        input_path=args.input,
        output_path=args.output,
        enriched_output_path=args.enriched_output,
        min_price_usd=args.min_price,
        max_price_usd=args.max_price,
        canonicalize_brand_case=args.canonicalize_brands,
        drop_exact_duplicates=args.deduplicate,
        dry_run=args.dry_run,
    )
    pipeline = SmartphoneCleaningPipeline(config)
    clean_df, report = pipeline.run()
    if (
        args.enriched_output is not None
        and not args.dry_run
        and pipeline.enriched_df is not None
    ):
        derived = pipeline.compute_hardware_ratios(pipeline.enriched_df)
        derived.to_csv(args.enriched_output, index=False)

    pipeline.print_console_summary(clean_df, report)

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        print(f"\nSaved cleaning telemetry report to {args.report_json}")

    if args.report_markdown is not None:
        args.report_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.report_markdown.write_text(
            pipeline.format_markdown_summary(clean_df, report), encoding="utf-8"
        )
        print(f"Saved Markdown cleaning summary to {args.report_markdown}")


if __name__ == "__main__":
    main()
