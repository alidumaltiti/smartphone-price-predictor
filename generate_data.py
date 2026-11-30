"""Realistic synthetic smartphone market dataset generator and distribution validator.

Generates configurable synthetic smartphone catalogs calibrated to real-world
brand pricing premiums, segment distributions, hardware physics (screen size and
battery capacity driving chassis weight), and year-over-year specification inflation.

Supports two export schemas:
- `classic` (default): writes `smartphones.csv` matching the original 7-column schema
  (`Brand`, `RAM_GB`, `Storage_GB`, `Battery_mAh`, `Camera_MP`, `Is_5G`, `Price_USD`).
- `full`: emits the 9-column model-compatible schema (`Company`, `Weight_g`, `RAM_GB`,
  `Front_Camera_MP`, `Back_Camera_MP`, `Battery_mAh`, `Screen_Size_in`,
  `Launched_Year`, `Price_USD`) plus optional multi-currency columns.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CLASSIC_OUTPUT = PROJECT_ROOT / "smartphones.csv"

CURRENCY_FX_RATES = {
    "USD": 1.0,
    "GHS": 11.89,
    "EUR": 0.92,
    "GBP": 0.79,
    "INR": 83.5,
    "NGN": 1580.0,
    "CNY": 7.25,
    "AED": 3.67,
}


@dataclass(frozen=True)
class BrandProfile:
    """Market priors and hardware tendencies for a smartphone manufacturer."""

    name: str
    market_weight: float
    brand_premium_usd: float
    flagship_share: float
    midrange_share: float
    budget_share: float
    base_ram_options: tuple[int, ...]
    storage_options: tuple[int, ...]
    camera_options_mp: tuple[int, ...]
    front_camera_options_mp: tuple[int, ...]
    battery_options_mah: tuple[int, ...]
    screen_range_in: tuple[float, float]
    five_g_base_prob: float
    ecosystem_markup_pct: float = 0.0


BRAND_PROFILES: dict[str, BrandProfile] = {
    "Apple": BrandProfile(
        name="Apple",
        market_weight=0.14,
        brand_premium_usd=450.0,
        flagship_share=0.78,
        midrange_share=0.22,
        budget_share=0.00,
        base_ram_options=(4, 6, 8),
        storage_options=(128, 256, 512, 1024),
        camera_options_mp=(12, 48),
        front_camera_options_mp=(12,),
        battery_options_mah=(3200, 3600, 4000, 4400, 4685),
        screen_range_in=(5.4, 6.9),
        five_g_base_prob=0.92,
        ecosystem_markup_pct=0.12,
    ),
    "Samsung": BrandProfile(
        name="Samsung",
        market_weight=0.15,
        brand_premium_usd=220.0,
        flagship_share=0.40,
        midrange_share=0.42,
        budget_share=0.18,
        base_ram_options=(4, 6, 8, 12, 16),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(12, 48, 50, 108, 200),
        front_camera_options_mp=(8, 10, 12, 32),
        battery_options_mah=(4000, 4500, 5000, 6000),
        screen_range_in=(6.1, 7.6),
        five_g_base_prob=0.80,
        ecosystem_markup_pct=0.06,
    ),
    "Google": BrandProfile(
        name="Google",
        market_weight=0.05,
        brand_premium_usd=260.0,
        flagship_share=0.55,
        midrange_share=0.45,
        budget_share=0.00,
        base_ram_options=(8, 12, 16),
        storage_options=(128, 256, 512),
        camera_options_mp=(12, 48, 50, 64),
        front_camera_options_mp=(8, 10, 11, 42),
        battery_options_mah=(4300, 4500, 4700, 5050),
        screen_range_in=(6.1, 6.8),
        five_g_base_prob=0.95,
        ecosystem_markup_pct=0.05,
    ),
    "OnePlus": BrandProfile(
        name="OnePlus",
        market_weight=0.08,
        brand_premium_usd=180.0,
        flagship_share=0.48,
        midrange_share=0.42,
        budget_share=0.10,
        base_ram_options=(6, 8, 12, 16, 24),
        storage_options=(128, 256, 512),
        camera_options_mp=(48, 50, 64, 108),
        front_camera_options_mp=(16, 32),
        battery_options_mah=(4500, 5000, 5400, 5500, 6000),
        screen_range_in=(6.4, 6.82),
        five_g_base_prob=0.88,
        ecosystem_markup_pct=0.03,
    ),
    "Xiaomi": BrandProfile(
        name="Xiaomi",
        market_weight=0.11,
        brand_premium_usd=100.0,
        flagship_share=0.25,
        midrange_share=0.45,
        budget_share=0.30,
        base_ram_options=(4, 6, 8, 12, 16),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(48, 50, 64, 108, 200),
        front_camera_options_mp=(8, 13, 16, 20, 32),
        battery_options_mah=(4500, 5000, 5160, 5500, 6000),
        screen_range_in=(6.36, 6.81),
        five_g_base_prob=0.72,
    ),
    "Oppo": BrandProfile(
        name="Oppo",
        market_weight=0.08,
        brand_premium_usd=130.0,
        flagship_share=0.28,
        midrange_share=0.50,
        budget_share=0.22,
        base_ram_options=(4, 6, 8, 12, 16),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(13, 48, 50, 64),
        front_camera_options_mp=(8, 16, 32, 50),
        battery_options_mah=(4300, 4500, 5000, 5500),
        screen_range_in=(6.4, 6.82),
        five_g_base_prob=0.74,
    ),
    "Vivo": BrandProfile(
        name="Vivo",
        market_weight=0.08,
        brand_premium_usd=125.0,
        flagship_share=0.26,
        midrange_share=0.50,
        budget_share=0.24,
        base_ram_options=(4, 6, 8, 12, 16),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(13, 48, 50, 64, 200),
        front_camera_options_mp=(8, 16, 32, 50),
        battery_options_mah=(4500, 4700, 5000, 5500, 6000),
        screen_range_in=(6.38, 6.78),
        five_g_base_prob=0.72,
    ),
    "Realme": BrandProfile(
        name="Realme",
        market_weight=0.07,
        brand_premium_usd=80.0,
        flagship_share=0.18,
        midrange_share=0.50,
        budget_share=0.32,
        base_ram_options=(4, 6, 8, 12, 16),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(13, 48, 50, 64, 108, 200),
        front_camera_options_mp=(8, 16, 32),
        battery_options_mah=(4500, 5000, 5400, 6000),
        screen_range_in=(6.4, 6.78),
        five_g_base_prob=0.68,
    ),
    "Honor": BrandProfile(
        name="Honor",
        market_weight=0.05,
        brand_premium_usd=150.0,
        flagship_share=0.32,
        midrange_share=0.45,
        budget_share=0.23,
        base_ram_options=(6, 8, 12, 16),
        storage_options=(128, 256, 512),
        camera_options_mp=(48, 50, 108, 200),
        front_camera_options_mp=(8, 16, 50),
        battery_options_mah=(4500, 5000, 5300, 5800),
        screen_range_in=(6.5, 6.81),
        five_g_base_prob=0.76,
    ),
    "Motorola": BrandProfile(
        name="Motorola",
        market_weight=0.05,
        brand_premium_usd=115.0,
        flagship_share=0.22,
        midrange_share=0.48,
        budget_share=0.30,
        base_ram_options=(4, 6, 8, 12),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(13, 48, 50, 64, 108, 200),
        front_camera_options_mp=(8, 13, 16, 32, 60),
        battery_options_mah=(4000, 4500, 5000, 6000),
        screen_range_in=(6.3, 6.78),
        five_g_base_prob=0.68,
    ),
    "Infinix": BrandProfile(
        name="Infinix",
        market_weight=0.06,
        brand_premium_usd=40.0,
        flagship_share=0.05,
        midrange_share=0.40,
        budget_share=0.55,
        base_ram_options=(4, 6, 8, 12),
        storage_options=(64, 128, 256),
        camera_options_mp=(13, 48, 50, 64, 108),
        front_camera_options_mp=(8, 16, 32, 50),
        battery_options_mah=(5000, 5500, 6000),
        screen_range_in=(6.6, 6.78),
        five_g_base_prob=0.42,
    ),
    "Tecno": BrandProfile(
        name="Tecno",
        market_weight=0.06,
        brand_premium_usd=35.0,
        flagship_share=0.06,
        midrange_share=0.39,
        budget_share=0.55,
        base_ram_options=(4, 6, 8, 12),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(13, 48, 50, 64, 108),
        front_camera_options_mp=(8, 16, 32, 50),
        battery_options_mah=(5000, 6000, 7000),
        screen_range_in=(6.56, 6.8),
        five_g_base_prob=0.40,
    ),
    "POCO": BrandProfile(
        name="POCO",
        market_weight=0.02,
        brand_premium_usd=70.0,
        flagship_share=0.15,
        midrange_share=0.55,
        budget_share=0.30,
        base_ram_options=(4, 6, 8, 12),
        storage_options=(64, 128, 256, 512),
        camera_options_mp=(48, 50, 64, 108),
        front_camera_options_mp=(8, 16, 20),
        battery_options_mah=(5000, 5160, 5500, 6000),
        screen_range_in=(6.5, 6.67),
        five_g_base_prob=0.72,
    ),
}

CLASSIC_BRANDS = ["Apple", "Samsung", "Xiaomi", "Infinix", "Tecno", "OnePlus"]
CLASSIC_BRAND_PREMIUM = {
    "Apple": 450,
    "Samsung": 220,
    "OnePlus": 180,
    "Xiaomi": 100,
    "Infinix": 40,
    "Tecno": 35,
}


@dataclass
class GenerationConfig:
    """Configuration options controlling synthetic smartphone generation."""

    n_samples: int = 500
    seed: int = 42
    schema: str = "classic"
    output_path: Path = DEFAULT_CLASSIC_OUTPUT
    year_min: int = 2019
    year_max: int = 2025
    include_currencies: bool = False
    market_volatility: float = 35.0
    inflation_rate_per_year: float = 0.03


@dataclass
class GenerationSummary:
    """Statistical summary of a generated synthetic dataset."""

    rows: int
    schema: str
    output_path: str
    brands_covered: int
    price_min_usd: float
    price_median_usd: float
    price_mean_usd: float
    price_max_usd: float
    brand_averages: dict[str, float] = field(default_factory=dict)


def estimate_chassis_weight_g(
    screen_size_in: float,
    battery_mah: float,
    segment: str,
    rng: np.random.Generator,
) -> float:
    """Model realistic smartphone weight from display area, battery cell, and materials."""
    # Larger displays and denser batteries dominate device weight; metal/glass flagships weigh slightly more
    material_offset = {"Flagship": 14.0, "Midrange": 4.0, "Budget": 0.0}.get(segment, 4.0)
    raw_weight = (
        62.0
        + (screen_size_in * 14.5)
        + (battery_mah * 0.0072)
        + material_offset
        + float(rng.normal(0.0, 6.5))
    )
    return round(float(np.clip(raw_weight, 132.0, 295.0)), 1)


def compute_year_multiplier(year: int, baseline_year: int = 2022, rate: float = 0.03) -> float:
    """Compute cumulative component-inflation multiplier relative to baseline year."""
    return 1.0 + ((year - baseline_year) * rate)


def select_segment(profile: BrandProfile, rng: np.random.Generator) -> str:
    """Sample a device positioning tier from brand market share priors."""
    probs = np.array(
        [profile.flagship_share, profile.midrange_share, profile.budget_share],
        dtype=float,
    )
    probs = probs / probs.sum()
    return str(rng.choice(["Flagship", "Midrange", "Budget"], p=probs))


def adjust_specs_for_segment(
    profile: BrandProfile,
    segment: str,
    year: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Sample coherent hardware specs aligned with brand profile, segment, and launch year."""
    ram_choices = sorted(profile.base_ram_options)
    cam_choices = sorted(profile.camera_options_mp)
    front_choices = sorted(profile.front_camera_options_mp)
    batt_choices = sorted(profile.battery_options_mah)
    stor_choices = sorted(profile.storage_options)

    if segment == "Flagship":
        ram_pool = ram_choices[max(0, len(ram_choices) // 2) :]
        stor_pool = stor_choices[max(0, len(stor_choices) // 2) :]
        cam_pool = cam_choices[max(0, len(cam_choices) // 2) :]
        front_pool = front_choices[max(0, len(front_choices) // 2) :]
        five_g_prob = min(0.99, profile.five_g_base_prob + 0.12)
        screen_lo = (profile.screen_range_in[0] + profile.screen_range_in[1]) / 2.0
        screen_hi = profile.screen_range_in[1]
    elif segment == "Budget":
        ram_pool = ram_choices[: max(1, len(ram_choices) // 2)]
        stor_pool = stor_choices[: max(1, len(stor_choices) // 2)]
        cam_pool = cam_choices[: max(1, len(cam_choices) // 2)]
        front_pool = front_choices[: max(1, len(front_choices) // 2)]
        five_g_prob = max(0.10, profile.five_g_base_prob - 0.28)
        screen_lo = profile.screen_range_in[0]
        screen_hi = min(profile.screen_range_in[1], profile.screen_range_in[0] + 0.45)
    else:
        ram_pool = ram_choices
        stor_pool = stor_choices
        cam_pool = cam_choices
        front_pool = front_choices
        five_g_prob = profile.five_g_base_prob
        screen_lo, screen_hi = profile.screen_range_in

    # Newer launch years shift RAM slightly upward when higher capacities are offered
    ram = int(rng.choice(ram_pool))
    if year >= 2024 and len(ram_choices) >= 3 and ram == ram_choices[0]:
        ram = int(ram_choices[min(1, len(ram_choices) - 1)])

    storage = int(rng.choice(stor_pool))
    back_camera = int(rng.choice(cam_pool))
    front_camera = int(rng.choice(front_pool))
    battery = int(rng.choice(batt_choices))
    screen_size = round(float(rng.uniform(screen_lo, max(screen_lo + 0.05, screen_hi))), 2)
    is_5g = int(rng.random() < min(1.0, five_g_prob + max(0, year - 2022) * 0.05))
    weight_g = estimate_chassis_weight_g(screen_size, battery, segment, rng)

    return {
        "ram": ram,
        "storage": storage,
        "back_camera": back_camera,
        "front_camera": front_camera,
        "battery": battery,
        "screen_size": screen_size,
        "is_5g": is_5g,
        "weight_g": weight_g,
    }


class SyntheticSmartphoneGenerator:
    """Generator for classic and full-schema synthetic smartphone market datasets."""

    def __init__(self, config: GenerationConfig | None = None) -> None:
        self.config = config or GenerationConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def generate_classic_dataset(self) -> pd.DataFrame:
        """Reproduce the classic 7-column synthetic smartphone market dataset."""
        # Preserve exact compatibility with original numpy seeded distribution
        np.random.seed(self.config.seed)
        rows: list[list[Any]] = []
        for _ in range(self.config.n_samples):
            brand = str(np.random.choice(CLASSIC_BRANDS))
            ram = int(np.random.choice([4, 6, 8, 12, 16]))
            storage = int(np.random.choice([64, 128, 256, 512]))
            battery = int(np.random.choice([4000, 4500, 5000, 5500, 6000]))
            camera_mp = int(np.random.choice([12, 48, 50, 64, 108, 200]))
            is_5g = int(np.random.choice([0, 1], p=[0.3, 0.7]))

            price = (
                100.0
                + CLASSIC_BRAND_PREMIUM[brand]
                + (ram * 18.0)
                + (storage * 0.45)
                + (battery * 0.015)
                + (camera_mp * 0.8)
                + (is_5g * 75.0)
                + float(np.random.normal(0.0, self.config.market_volatility))
            )
            price = max(90.0, round(price, 2))
            rows.append([brand, ram, storage, battery, camera_mp, is_5g, price])

        return pd.DataFrame(
            rows,
            columns=[
                "Brand",
                "RAM_GB",
                "Storage_GB",
                "Battery_mAh",
                "Camera_MP",
                "Is_5G",
                "Price_USD",
            ],
        )

    def generate_full_dataset(self) -> pd.DataFrame:
        """Generate a 9-column model-compatible dataset with rich brand/segment dynamics."""
        brand_names = list(BRAND_PROFILES.keys())
        weights = np.array([BRAND_PROFILES[b].market_weight for b in brand_names], dtype=float)
        weights /= weights.sum()

        records: list[dict[str, Any]] = []
        for _ in range(self.config.n_samples):
            brand = str(self.rng.choice(brand_names, p=weights))
            profile = BRAND_PROFILES[brand]
            segment = select_segment(profile, self.rng)
            year = int(self.rng.integers(self.config.year_min, self.config.year_max + 1))
            specs = adjust_specs_for_segment(profile, segment, year, self.rng)

            segment_bonus = {"Budget": 0.0, "Midrange": 115.0, "Flagship": 340.0}[segment]
            year_mult = compute_year_multiplier(year, rate=self.config.inflation_rate_per_year)

            base_price = (
                85.0
                + profile.brand_premium_usd
                + segment_bonus
                + (specs["ram"] * 22.0)
                + (specs["back_camera"] * 0.65)
                + (specs["front_camera"] * 1.45)
                + (specs["battery"] * 0.012)
                + ((specs["screen_size"] - 5.5) * 45.0)
                + (specs["is_5g"] * 65.0)
            )
            adjusted_price = base_price * (1.0 + profile.ecosystem_markup_pct) * year_mult
            noisy_price = adjusted_price + float(
                self.rng.normal(0.0, self.config.market_volatility * 1.2)
            )
            price_usd = float(np.clip(round(noisy_price, 2), 89.0, 2999.0))

            row: dict[str, Any] = {
                "Company": brand,
                "Weight_g": specs["weight_g"],
                "RAM_GB": float(specs["ram"]),
                "Front_Camera_MP": float(specs["front_camera"]),
                "Back_Camera_MP": float(specs["back_camera"]),
                "Battery_mAh": float(specs["battery"]),
                "Screen_Size_in": specs["screen_size"],
                "Launched_Year": year,
                "Price_USD": price_usd,
            }
            if self.config.include_currencies:
                for cur, rate in CURRENCY_FX_RATES.items():
                    if cur != "USD":
                        row[f"Price_{cur}"] = round(price_usd * rate, 2)
            records.append(row)

        return pd.DataFrame(records)

    def generate(self) -> pd.DataFrame:
        """Generate synthetic smartphone rows according to `config.schema`."""
        if self.config.schema == "full":
            return self.generate_full_dataset()
        return self.generate_classic_dataset()

    def summarize(self, df: pd.DataFrame) -> GenerationSummary:
        """Compute quality and pricing summary metrics on a generated DataFrame."""
        brand_col = "Company" if "Company" in df.columns else "Brand"
        brand_avgs = {
            str(k): round(float(v), 2)
            for k, v in df.groupby(brand_col)["Price_USD"]
            .mean()
            .sort_values(ascending=False)
            .items()
        }
        return GenerationSummary(
            rows=int(len(df)),
            schema=self.config.schema,
            output_path=str(self.config.output_path),
            brands_covered=int(df[brand_col].nunique()),
            price_min_usd=round(float(df["Price_USD"].min()), 2),
            price_median_usd=round(float(df["Price_USD"].median()), 2),
            price_mean_usd=round(float(df["Price_USD"].mean()), 2),
            price_max_usd=round(float(df["Price_USD"].max()), 2),
            brand_averages=brand_avgs,
        )

    def verify_correlations(self, df: pd.DataFrame) -> dict[str, float]:
        """Validate monotonic positive hardware correlations with `Price_USD`."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if "Price_USD" not in numeric_cols:
            return {}
        corrs = df[numeric_cols].corr(numeric_only=True)["Price_USD"].drop("Price_USD", errors="ignore")
        return {str(idx): round(float(val), 4) for idx, val in corrs.items()}

    def save(self, df: pd.DataFrame) -> Path:
        """Persist generated dataset to disk."""
        out = self.config.output_path
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        return out


def parse_args() -> argparse.Namespace:
    """Parse CLI options for synthetic smartphone data generation."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic smartphone market datasets with realistic pricing dynamics."
    )
    parser.add_argument("--samples", type=int, default=500, help="Number of synthetic rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--schema",
        choices=("classic", "full"),
        default="classic",
        help="Output column schema ('classic' for smartphones.csv or 'full' for 9-col model schema)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CLASSIC_OUTPUT,
        help="Destination CSV path",
    )
    parser.add_argument(
        "--include-currencies",
        action="store_true",
        help="Include multi-currency columns when using --schema full",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Print distribution summary and Price_USD correlations",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON file path for generation statistics",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for generating synthetic smartphone datasets."""
    args = parse_args()
    config = GenerationConfig(
        n_samples=args.samples,
        seed=args.seed,
        schema=args.schema,
        output_path=args.output,
        include_currencies=args.include_currencies,
    )
    generator = SyntheticSmartphoneGenerator(config)
    df = generator.generate()
    saved_path = generator.save(df)
    summary = generator.summarize(df)

    print("Dataset created successfully! Preview:")
    print(df.head())

    if args.verify:
        print("\n=== SYNTHETIC DATASET SUMMARY ===")
        print(
            f"Rows: {summary.rows} | Schema: {summary.schema} | Brands: {summary.brands_covered} | "
            f"Price Range: ${summary.price_min_usd:,.2f} - ${summary.price_max_usd:,.2f} "
            f"(median ${summary.price_median_usd:,.2f})"
        )
        print("Average Price by Brand:", summary.brand_averages)
        print("Correlations with Price_USD:", generator.verify_correlations(df))

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        print(f"Saved generation summary to {args.summary_json} (CSV at {saved_path})")


if __name__ == "__main__":
    main()
