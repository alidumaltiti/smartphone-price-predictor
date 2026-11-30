"""Comprehensive data inspection and diagnostic audit suite for smartphone datasets.

This module inspects the raw smartphone catalog (`data/mobiles.csv`) and optional
cleaned dataset (`data/cleaned_mobiles.csv`), reporting schema completeness, encoding
behavior, regex extractability, brand casing inconsistencies, duplicate records,
regional price parity, processor taxonomy coverage, and outlier bounds.

Running `python inspect_data.py` preserves a readable terminal summary while supporting
structured `--json` and `--markdown` exports for downstream reporting.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RAW_PATH = PROJECT_ROOT / "data" / "mobiles.csv"
DEFAULT_CLEANED_PATH = PROJECT_ROOT / "data" / "cleaned_mobiles.csv"

EXPECTED_RAW_COLUMNS = [
    "Company Name",
    "Model Name",
    "Mobile Weight",
    "RAM",
    "Front Camera",
    "Back Camera",
    "Processor",
    "Battery Capacity",
    "Screen Size",
    "Launched Price (Pakistan)",
    "Launched Price (India)",
    "Launched Price (China)",
    "Launched Price (USA)",
    "Launched Price (Dubai)",
    "Launched Year",
]

NUMERIC_TEXT_COLUMNS = [
    "Mobile Weight",
    "RAM",
    "Front Camera",
    "Back Camera",
    "Battery Capacity",
    "Screen Size",
    "Launched Price (Pakistan)",
    "Launched Price (India)",
    "Launched Price (China)",
    "Launched Price (USA)",
    "Launched Price (Dubai)",
]

REFERENCE_USD_RATES = {
    "Launched Price (Pakistan)": 278.0,
    "Launched Price (India)": 83.5,
    "Launched Price (China)": 7.25,
    "Launched Price (USA)": 1.0,
    "Launched Price (Dubai)": 3.67,
}

PROCESSOR_KEYWORDS = {
    "Qualcomm Snapdragon": ("snapdragon", "qualcomm", "sm8", "sm7", "sm6"),
    "MediaTek Dimensity/Helio": ("dimensity", "helio", "mediatek", "mt"),
    "Apple Silicon": ("a1", "a14", "a15", "a16", "a17", "a18", "bionic", "apple"),
    "Samsung Exynos": ("exynos",),
    "Google Tensor": ("tensor",),
    "Huawei Kirin": ("kirin",),
    "Unisoc": ("unisoc", "spreadtrum", "tiger"),
}

CAMERA_PATTERN = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class EncodingLoadResult:
    """Metadata describing how a CSV file was decoded from disk."""

    path: str
    encoding_used: str
    file_size_bytes: int
    row_count: int
    column_count: int


@dataclass
class ColumnAudit:
    """Schema and completeness metrics for a single dataset column."""

    name: str
    dtype: str
    non_null_count: int
    null_count: int
    blank_string_count: int
    unique_count: int
    completeness_pct: float
    sample_values: list[str] = field(default_factory=list)


@dataclass
class ExtractionAudit:
    """Numeric regex extractability statistics for semi-structured string fields."""

    column: str
    total_rows: int
    parsed_count: int
    failed_count: int
    parse_rate_pct: float
    min_value: float | None
    median_value: float | None
    max_value: float | None
    failed_examples: list[str] = field(default_factory=list)


@dataclass
class BrandAuditEntry:
    """Distribution and casing summary for a smartphone brand."""

    canonical_brand: str
    raw_variants: list[str]
    model_count: int
    year_min: int | None
    year_max: int | None
    median_usa_price: float | None


@dataclass
class OutlierDiagnostic:
    """IQR and domain-bound outlier profile for a parsed numeric series."""

    field_name: str
    count: int
    mean: float
    std: float
    p05: float
    q1: float
    median: float
    q3: float
    p95: float
    iqr_lower: float
    iqr_upper: float
    iqr_outlier_count: int
    domain_bounds: tuple[float, float] | None
    domain_outlier_count: int


@dataclass
class RegionalParityCheck:
    """Cross-market pricing comparison against USD launch price."""

    column: str
    implied_fx_rate: float
    valid_pair_count: int
    median_usd_equivalent: float
    median_ratio_to_usa: float
    p10_ratio: float
    p90_ratio: float


def extract_first_number(value: Any) -> float | None:
    """Extract the first integer or decimal number from a string cell."""
    if pd.isna(value):
        return None
    cleaned = str(value).replace(",", "").strip()
    match = CAMERA_PATTERN.search(cleaned)
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def extract_all_numbers(value: Any) -> list[float]:
    """Extract all numeric values from a multi-sensor or multi-value specification."""
    if pd.isna(value):
        return []
    cleaned = str(value).replace(",", "")
    results: list[float] = []
    for token in CAMERA_PATTERN.findall(cleaned):
        try:
            results.append(float(token))
        except ValueError:
            continue
    return results


def classify_processor_family(processor_name: Any) -> str:
    """Map raw processor descriptions into major silicon vendor families."""
    if pd.isna(processor_name):
        return "Missing / Unknown"
    lowered = str(processor_name).strip().lower()
    if not lowered:
        return "Missing / Unknown"
    for family, keywords in PROCESSOR_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return family
    return "Other / Specialized"


def compute_iqr_profile(
    series: pd.Series,
    field_name: str,
    domain_bounds: tuple[float, float] | None = None,
) -> OutlierDiagnostic | None:
    """Compute quantile, IQR fence, and domain-bound statistics for numeric values."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return None
    q1 = float(clean.quantile(0.25))
    median = float(clean.quantile(0.50))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    iqr_lower = q1 - 1.5 * iqr
    iqr_upper = q3 + 1.5 * iqr
    iqr_outliers = int(((clean < iqr_lower) | (clean > iqr_upper)).sum())
    domain_outliers = 0
    if domain_bounds is not None:
        lo, hi = domain_bounds
        domain_outliers = int(((clean < lo) | (clean > hi)).sum())
    return OutlierDiagnostic(
        field_name=field_name,
        count=int(len(clean)),
        mean=round(float(clean.mean()), 3),
        std=round(float(clean.std(ddof=1)) if len(clean) > 1 else 0.0, 3),
        p05=round(float(clean.quantile(0.05)), 3),
        q1=round(q1, 3),
        median=round(median, 3),
        q3=round(q3, 3),
        p95=round(float(clean.quantile(0.95)), 3),
        iqr_lower=round(iqr_lower, 3),
        iqr_upper=round(iqr_upper, 3),
        iqr_outlier_count=iqr_outliers,
        domain_bounds=domain_bounds,
        domain_outlier_count=domain_outliers,
    )


class SmartphoneDataInspector:
    """End-to-end diagnostic inspector for raw and cleaned smartphone datasets."""

    def __init__(
        self,
        raw_path: Path | str = DEFAULT_RAW_PATH,
        cleaned_path: Path | str = DEFAULT_CLEANED_PATH,
    ) -> None:
        self.raw_path = Path(raw_path)
        self.cleaned_path = Path(cleaned_path)
        self.raw_df: pd.DataFrame | None = None
        self.cleaned_df: pd.DataFrame | None = None
        self.load_meta: EncodingLoadResult | None = None

    def load_raw_dataset(self) -> pd.DataFrame:
        """Load the raw CSV file with automatic fallback across common encodings."""
        if not self.raw_path.exists():
            raise FileNotFoundError(f"Raw dataset not found at: {self.raw_path}")

        encodings = ("utf-8", "utf-8-sig", "latin1", "cp1252")
        last_error: Exception | None = None
        for enc in encodings:
            try:
                frame = pd.read_csv(self.raw_path, encoding=enc)
                self.raw_df = frame
                self.load_meta = EncodingLoadResult(
                    path=str(self.raw_path),
                    encoding_used=enc,
                    file_size_bytes=self.raw_path.stat().st_size,
                    row_count=int(frame.shape[0]),
                    column_count=int(frame.shape[1]),
                )
                return frame
            except UnicodeDecodeError as exc:
                last_error = exc
        raise UnicodeDecodeError(
            "utf-8",
            b"",
            0,
            1,
            f"Failed to decode {self.raw_path} with {encodings}: {last_error}",
        )

    def load_cleaned_dataset(self) -> pd.DataFrame | None:
        """Load the cleaned CSV dataset if present on disk."""
        if not self.cleaned_path.exists():
            self.cleaned_df = None
            return None
        self.cleaned_df = pd.read_csv(self.cleaned_path)
        return self.cleaned_df

    def _require_raw(self) -> pd.DataFrame:
        if self.raw_df is None:
            return self.load_raw_dataset()
        return self.raw_df

    def audit_schema(self) -> dict[str, Any]:
        """Validate expected column presence and generate per-column quality metrics."""
        df = self._require_raw()
        actual_cols = df.columns.tolist()
        missing_expected = [c for c in EXPECTED_RAW_COLUMNS if c not in actual_cols]
        unexpected = [c for c in actual_cols if c not in EXPECTED_RAW_COLUMNS]

        column_audits: list[ColumnAudit] = []
        total_rows = max(len(df), 1)
        for col in actual_cols:
            series = df[col]
            null_count = int(series.isna().sum())
            non_null = int(series.notna().sum())
            blank_count = 0
            if series.dtype == object:
                blank_count = int(series.dropna().astype(str).str.strip().eq("").sum())
            samples = [str(v) for v in series.dropna().head(3).tolist()]
            column_audits.append(
                ColumnAudit(
                    name=col,
                    dtype=str(series.dtype),
                    non_null_count=non_null,
                    null_count=null_count,
                    blank_string_count=blank_count,
                    unique_count=int(series.nunique(dropna=True)),
                    completeness_pct=round((non_null / total_rows) * 100.0, 2),
                    sample_values=samples,
                )
            )
        return {
            "missing_expected_columns": missing_expected,
            "unexpected_columns": unexpected,
            "columns": [asdict(item) for item in column_audits],
        }

    def audit_numeric_extraction(self) -> list[ExtractionAudit]:
        """Measure regex extraction reliability across semi-structured raw columns."""
        df = self._require_raw()
        audits: list[ExtractionAudit] = []
        for col in NUMERIC_TEXT_COLUMNS:
            if col not in df.columns:
                continue
            parsed = df[col].apply(extract_first_number)
            failed_mask = parsed.isna()
            failed_examples = (
                df.loc[failed_mask, col].fillna("<NaN>").astype(str).unique().tolist()[:5]
            )
            valid = parsed.dropna()
            total = len(df)
            parsed_count = int(valid.shape[0])
            audits.append(
                ExtractionAudit(
                    column=col,
                    total_rows=total,
                    parsed_count=parsed_count,
                    failed_count=int(failed_mask.sum()),
                    parse_rate_pct=round((parsed_count / max(total, 1)) * 100.0, 2),
                    min_value=round(float(valid.min()), 2) if not valid.empty else None,
                    median_value=round(float(valid.median()), 2) if not valid.empty else None,
                    max_value=round(float(valid.max()), 2) if not valid.empty else None,
                    failed_examples=failed_examples,
                )
            )
        return audits

    def audit_brands(self) -> dict[str, Any]:
        """Inspect brand counts, case collisions, and price ranges per brand."""
        df = self._require_raw()
        if "Company Name" not in df.columns:
            return {"entries": [], "case_collisions": {}}

        working = df.copy()
        working["_raw_brand"] = working["Company Name"].astype(str).str.strip()
        working["_canonical"] = working["_raw_brand"].str.lower()
        working["_usa_price"] = (
            working["Launched Price (USA)"].apply(extract_first_number)
            if "Launched Price (USA)" in working.columns
            else np.nan
        )
        working["_year"] = pd.to_numeric(working.get("Launched Year"), errors="coerce")

        collisions: dict[str, list[str]] = {}
        entries: list[BrandAuditEntry] = []
        for canon, grp in working.groupby("_canonical", sort=True):
            variants = sorted(grp["_raw_brand"].unique().tolist())
            if len(variants) > 1:
                collisions[canon] = variants
            display_name = variants[0]
            valid_years = grp["_year"].dropna()
            valid_prices = grp["_usa_price"].dropna()
            entries.append(
                BrandAuditEntry(
                    canonical_brand=display_name,
                    raw_variants=variants,
                    model_count=int(len(grp)),
                    year_min=int(valid_years.min()) if not valid_years.empty else None,
                    year_max=int(valid_years.max()) if not valid_years.empty else None,
                    median_usa_price=(
                        round(float(valid_prices.median()), 2)
                        if not valid_prices.empty
                        else None
                    ),
                )
            )
        entries.sort(key=lambda item: item.model_count, reverse=True)
        return {
            "total_raw_brands": int(working["_raw_brand"].nunique()),
            "total_canonical_brands": len(entries),
            "case_collisions": collisions,
            "entries": [asdict(entry) for entry in entries],
        }

    def audit_duplicates(self) -> dict[str, Any]:
        """Check exact row duplicates and model-name key collisions."""
        df = self._require_raw()
        exact_dups = int(df.duplicated().sum())
        key_cols = [c for c in ("Company Name", "Model Name", "Launched Year") if c in df.columns]
        key_dups = 0
        sample_collisions: list[dict[str, Any]] = []
        if len(key_cols) == 3:
            dup_mask = df.duplicated(subset=key_cols, keep=False)
            key_dups = int(df.duplicated(subset=key_cols).sum())
            if dup_mask.any():
                sample_df = df.loc[dup_mask, key_cols + ["RAM", "Launched Price (USA)"]].head(10)
                sample_collisions = sample_df.to_dict(orient="records")
        return {
            "exact_duplicate_rows": exact_dups,
            "model_year_key_duplicates": key_dups,
            "sample_key_collisions": sample_collisions,
        }

    def audit_outliers(self) -> list[OutlierDiagnostic]:
        """Compute IQR and domain-range outlier statistics on parsed hardware fields."""
        df = self._require_raw()
        domain_rules: dict[str, tuple[str, tuple[float, float] | None]] = {
            "Weight_g": ("Mobile Weight", (80.0, 450.0)),
            "RAM_GB": ("RAM", (1.0, 32.0)),
            "Front_Camera_MP": ("Front Camera", (1.0, 100.0)),
            "Back_Camera_MP": ("Back Camera", (2.0, 250.0)),
            "Battery_mAh": ("Battery Capacity", (1000.0, 12000.0)),
            "Screen_Size_in": ("Screen Size", (3.5, 9.0)),
            "Price_USD": ("Launched Price (USA)", (50.0, 3500.0)),
            "Launched_Year": ("Launched Year", (2014.0, 2026.0)),
        }
        diagnostics: list[OutlierDiagnostic] = []
        for field_name, (raw_col, bounds) in domain_rules.items():
            if raw_col not in df.columns:
                continue
            parsed = (
                pd.to_numeric(df[raw_col], errors="coerce")
                if raw_col == "Launched Year"
                else df[raw_col].apply(extract_first_number)
            )
            profile = compute_iqr_profile(parsed, field_name, bounds)
            if profile is not None:
                diagnostics.append(profile)
        return diagnostics

    def audit_regional_parity(self) -> list[RegionalParityCheck]:
        """Compare regional launch prices against USA launch price using reference FX rates."""
        df = self._require_raw()
        if "Launched Price (USA)" not in df.columns:
            return []
        usa_usd = df["Launched Price (USA)"].apply(extract_first_number)
        checks: list[RegionalParityCheck] = []
        for col, fx_rate in REFERENCE_USD_RATES.items():
            if col not in df.columns or col == "Launched Price (USA)":
                continue
            local_price = df[col].apply(extract_first_number)
            converted_usd = local_price / fx_rate
            valid = pd.DataFrame({"usa": usa_usd, "regional": converted_usd}).dropna()
            valid = valid[(valid["usa"] >= 50) & (valid["usa"] <= 3500) & (valid["regional"] > 0)]
            if valid.empty:
                continue
            ratios = valid["regional"] / valid["usa"]
            checks.append(
                RegionalParityCheck(
                    column=col,
                    implied_fx_rate=fx_rate,
                    valid_pair_count=int(len(valid)),
                    median_usd_equivalent=round(float(valid["regional"].median()), 2),
                    median_ratio_to_usa=round(float(ratios.median()), 3),
                    p10_ratio=round(float(ratios.quantile(0.10)), 3),
                    p90_ratio=round(float(ratios.quantile(0.90)), 3),
                )
            )
        return checks

    def audit_processors_and_cameras(self) -> dict[str, Any]:
        """Summarize silicon vendor distribution and multi-sensor camera descriptions."""
        df = self._require_raw()
        proc_counts: dict[str, int] = {}
        if "Processor" in df.columns:
            families = df["Processor"].apply(classify_processor_family)
            proc_counts = {str(k): int(v) for k, v in families.value_counts().items()}

        multi_lens_count = 0
        foldable_screen_count = 0
        if "Back Camera" in df.columns:
            multi_lens_count = int(
                df["Back Camera"].dropna().apply(lambda x: len(extract_all_numbers(x)) > 1).sum()
            )
        if "Screen Size" in df.columns:
            foldable_screen_count = int(
                df["Screen Size"].dropna().apply(lambda x: len(extract_all_numbers(x)) > 1).sum()
            )
        return {
            "processor_families": proc_counts,
            "multi_lens_back_camera_rows": multi_lens_count,
            "dual_display_screen_rows": foldable_screen_count,
        }

    def audit_cleaned_comparison(self) -> dict[str, Any] | None:
        """Compare cleaned dataset statistics and feature correlations against raw input."""
        raw_df = self._require_raw()
        cleaned = self.load_cleaned_dataset()
        if cleaned is None or cleaned.empty:
            return None
        numeric_cols = cleaned.select_dtypes(include=[np.number]).columns.tolist()
        corr_with_price: dict[str, float] = {}
        if "Price_USD" in numeric_cols:
            corr_series = cleaned[numeric_cols].corr(numeric_only=True)["Price_USD"].drop(
                labels=["Price_USD"], errors="ignore"
            )
            corr_with_price = {
                str(idx): round(float(val), 4)
                for idx, val in corr_series.sort_values(ascending=False).items()
                if not math.isnan(val)
            }
        return {
            "cleaned_rows": int(len(cleaned)),
            "raw_rows": int(len(raw_df)),
            "retention_pct": round((len(cleaned) / max(len(raw_df), 1)) * 100.0, 2),
            "cleaned_columns": cleaned.columns.tolist(),
            "price_correlations": corr_with_price,
        }

    def build_full_report(self) -> dict[str, Any]:
        """Assemble all diagnostic sections into a structured dictionary report."""
        self.load_raw_dataset()
        return {
            "source_metadata": asdict(self.load_meta) if self.load_meta else {},
            "schema_audit": self.audit_schema(),
            "numeric_extraction": [asdict(item) for item in self.audit_numeric_extraction()],
            "brand_audit": self.audit_brands(),
            "duplicate_audit": self.audit_duplicates(),
            "outlier_diagnostics": [asdict(item) for item in self.audit_outliers()],
            "regional_parity": [asdict(item) for item in self.audit_regional_parity()],
            "hardware_tokens": self.audit_processors_and_cameras(),
            "cleaned_comparison": self.audit_cleaned_comparison(),
        }

    def format_markdown_report(self, report: dict[str, Any] | None = None) -> str:
        """Render the complete audit report as GitHub-flavored Markdown."""
        data = report or self.build_full_report()
        meta = data["source_metadata"]
        lines = [
            "# Smartphone Dataset Inspection Report",
            "",
            f"- **Source File**: `{meta.get('path', 'N/A')}`",
            f"- **Detected Encoding**: `{meta.get('encoding_used', 'N/A')}`",
            f"- **Dimensions**: {meta.get('row_count', 0)} rows x {meta.get('column_count', 0)} columns",
            "",
            "## Column Completeness",
            "| Column | Type | Non-Null | Missing | Unique | Completeness |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for col in data["schema_audit"]["columns"]:
            lines.append(
                f"| {col['name']} | `{col['dtype']}` | {col['non_null_count']} | "
                f"{col['null_count']} | {col['unique_count']} | {col['completeness_pct']}% |"
            )

        lines.extend(
            [
                "",
                "## Outlier & Domain Bounds",
                "| Field | Count | Median | IQR Bounds | IQR Outliers | Domain Outliers |",
                "|---|---:|---:|---|---:|---:|",
            ]
        )
        for item in data["outlier_diagnostics"]:
            lines.append(
                f"| {item['field_name']} | {item['count']} | {item['median']} | "
                f"[{item['iqr_lower']}, {item['iqr_upper']}] | {item['iqr_outlier_count']} | "
                f"{item['domain_outlier_count']} |"
            )

        brand_info = data["brand_audit"]
        if brand_info.get("case_collisions"):
            lines.extend(["", "## Brand Case Collisions"])
            for canon, variants in brand_info["case_collisions"].items():
                lines.append(f"- `{canon}` -> {variants}")

        if data.get("cleaned_comparison"):
            comp = data["cleaned_comparison"]
            lines.extend(
                [
                    "",
                    "## Cleaned Dataset Comparison",
                    f"- Retained **{comp['cleaned_rows']} / {comp['raw_rows']}** rows ({comp['retention_pct']}%).",
                    "- Top correlations with `Price_USD`: "
                    + ", ".join(f"`{k}` ({v:+.3f})" for k, v in comp["price_correlations"].items()),
                ]
            )
        return "\n".join(lines) + "\n"

    def print_summary(self, verbose: bool = False) -> dict[str, Any]:
        """Print classic inspection blocks plus enriched diagnostics to stdout."""
        df = self.load_raw_dataset()
        report = self.build_full_report()

        print("=== SHAPE (Rows, Columns) ===")
        print(df.shape)

        print("\n=== COLUMN NAMES ===")
        print(df.columns.tolist())

        print("\n=== DATA TYPES & MISSING VALUES ===")
        print(df.info())

        print("\n=== FIRST 3 ROWS ===")
        print(df.head(3))

        print("\n=== ENCODING & INTEGRITY DIAGNOSTICS ===")
        meta = report["source_metadata"]
        print(
            f"Encoding: {meta['encoding_used']} | Size: {meta['file_size_bytes']:,} bytes | "
            f"Exact duplicates: {report['duplicate_audit']['exact_duplicate_rows']} | "
            f"Model-year key duplicates: {report['duplicate_audit']['model_year_key_duplicates']}"
        )

        brand_audit = report["brand_audit"]
        print(
            f"Brands: {brand_audit['total_raw_brands']} raw "
            f"({brand_audit['total_canonical_brands']} canonical) | "
            f"Case collisions: {brand_audit['case_collisions'] or 'None'}"
        )

        print("\n=== NUMERIC EXTRACTION & OUTLIER PROFILE ===")
        for item in report["outlier_diagnostics"]:
            print(
                f"  {item['field_name']:<16} median={item['median']:<8} "
                f"range=[{item['p05']}, {item['p95']}] "
                f"iqr_outliers={item['iqr_outlier_count']} "
                f"domain_outliers={item['domain_outlier_count']}"
            )

        if report["regional_parity"]:
            print("\n=== REGIONAL LAUNCH PRICE PARITY (vs USA) ===")
            for parity in report["regional_parity"]:
                print(
                    f"  {parity['column']:<28} median_usd=${parity['median_usd_equivalent']:<7} "
                    f"median_ratio={parity['median_ratio_to_usa']}x "
                    f"(p10={parity['p10_ratio']}x, p90={parity['p90_ratio']}x)"
                )

        if verbose:
            print("\n=== PROCESSOR & MULTI-SENSOR SUMMARY ===")
            print(json.dumps(report["hardware_tokens"], indent=2))
            if report["cleaned_comparison"]:
                print("\n=== CLEANED CORRELATIONS WITH PRICE_USD ===")
                print(json.dumps(report["cleaned_comparison"]["price_correlations"], indent=2))

        return report


def parse_args() -> argparse.Namespace:
    """Parse CLI options for dataset inspection and report exports."""
    parser = argparse.ArgumentParser(
        description="Inspect raw and cleaned smartphone datasets for quality and anomalies."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH, help="Raw CSV path")
    parser.add_argument(
        "--cleaned", type=Path, default=DEFAULT_CLEANED_PATH, help="Cleaned CSV path"
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument(
        "--markdown", type=Path, default=None, help="Optional Markdown report output path"
    )
    parser.add_argument("--verbose", action="store_true", help="Print extended token breakdown")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for inspecting the smartphone catalog."""
    args = parse_args()
    inspector = SmartphoneDataInspector(raw_path=args.input, cleaned_path=args.cleaned)
    report = inspector.print_summary(verbose=args.verbose)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nExported JSON audit report to {args.json}")

    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(inspector.format_markdown_report(report), encoding="utf-8")
        print(f"Exported Markdown audit report to {args.markdown}")


if __name__ == "__main__":
    main()
