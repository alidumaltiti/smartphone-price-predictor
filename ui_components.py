"""Responsive multi-device UI system, SVG hardware visualizers, and asset engine.

Provides full-width browser styling, responsive breakpoints across smartphones,
tablets, laptops, and ultra-wide desktops, studio device image loaders, dynamic
hardware SVG illustrators, and shared dataset enrichment utilities.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
import html
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from clean_data import (
    assign_price_tier,
    classify_processor_vendor,
    extract_number,
    normalize_brand_label,
    parse_camera_metadata,
    parse_screen_metadata,
)

PROJECT_ROOT = Path(__file__).resolve().parent
ASSETS_IMAGE_DIR = PROJECT_ROOT / "assets" / "images"

IMAGE_ASSETS = {
    "hero": ASSETS_IMAGE_DIR / "hero_studio.png",
    "flagship": ASSETS_IMAGE_DIR / "tier_flagship.png",
    "foldable": ASSETS_IMAGE_DIR / "tier_foldable.png",
    "camerapro": ASSETS_IMAGE_DIR / "tier_camerapro.png",
    "gaming": ASSETS_IMAGE_DIR / "tier_gaming.png",
    "midrange": ASSETS_IMAGE_DIR / "tier_midrange.png",
    "budget": ASSETS_IMAGE_DIR / "tier_budget.png",
    "exploded": ASSETS_IMAGE_DIR / "hardware_exploded.png",
}

MULTI_CURRENCY_RATES = {
    "USD": ("$", 1.0, "US Dollar"),
    "GHS": ("GH₵ ", 11.89, "Ghana Cedi"),
    "NGN": ("₦", 1580.0, "Nigerian Naira"),
    "KES": ("KSh ", 129.0, "Kenyan Shilling"),
    "ZAR": ("R ", 18.1, "South African Rand"),
    "EUR": ("€", 0.92, "Euro"),
    "GBP": ("£", 0.79, "British Pound"),
    "INR": ("₹", 83.5, "Indian Rupee"),
    "CNY": ("¥", 7.25, "Chinese Yuan"),
    "AED": ("AED ", 3.67, "UAE Dirham"),
}

BRAND_ACCENT_COLORS = {
    "Apple": "#1D4ED8",
    "Samsung": "#2563EB",
    "Google": "#0284C7",
    "OnePlus": "#DC2626",
    "Xiaomi": "#EA580C",
    "Oppo": "#059669",
    "Vivo": "#2563EB",
    "Realme": "#CA8A04",
    "Honor": "#0891B2",
    "Huawei": "#BE123C",
    "Motorola": "#4F46E5",
    "Sony": "#0F172A",
    "Nokia": "#1E40AF",
    "Infinix": "#16A34A",
    "Tecno": "#0284C7",
    "POCO": "#D97706",
    "Poco": "#D97706",
    "iQOO": "#7C3AED",
    "Lenovo": "#DC2626",
}


@dataclass(frozen=True)
class KpiCardSpec:
    """Data container for a responsive dashboard metric card."""

    label: str
    value: str
    delta: str = ""
    tone: str = "blue"
    caption: str = ""


def get_brand_color(company: str) -> str:
    """Return a consistent brand accent color hex code."""
    return BRAND_ACCENT_COLORS.get(str(company).strip(), "#2563EB")


def inject_responsive_css() -> None:
    """Inject full-width, multi-device responsive CSS for mobile through 4K displays."""
    st.html(
        """
        <style>
        html {
            scroll-behavior: smooth;
        }
        .stApp {
            background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 360px, #F8FAFC 100%);
        }
        [data-testid="stHeader"] {
            background: rgba(248, 250, 252, 0.85);
            backdrop-filter: blur(8px);
        }
        [data-testid="stMainBlockContainer"],
        [data-testid="stAppViewContainer"] > .main .block-container,
        .main .block-container {
            max-width: 100% !important;
            width: 100% !important;
            padding-top: clamp(3.1rem, 4.2vw, 3.8rem) !important;
            padding-bottom: clamp(1.5rem, 3vw, 2.75rem) !important;
            padding-left: clamp(0.85rem, 2.4vw, 2.4rem) !important;
            padding-right: clamp(0.85rem, 2.4vw, 2.4rem) !important;
        }
        [data-testid="stSidebar"] {
            background-color: #F8FAFC;
            border-right: 1px solid #E2E8F0;
        }
        .section-anchor {
            scroll-margin-top: 4.5rem;
            height: 1px;
        }
        /* Top Sticky Navigation Bar */
        .studio-navbar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem 1.25rem;
            background: rgba(255, 255, 255, 0.96);
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 0.7rem 1.15rem;
            box-shadow: 0 8px 24px -16px rgba(15, 23, 42, 0.18);
            margin-bottom: 1rem;
        }
        .nav-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            font-weight: 800;
            font-size: 1.05rem;
            color: #0F172A;
            letter-spacing: -0.01em;
        }
        .nav-brand-tag {
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.14rem 0.55rem;
            font-size: 0.72rem;
            font-weight: 700;
        }
        .nav-links {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.4rem;
        }
        .nav-pill {
            display: inline-block;
            text-decoration: none !important;
            color: #334155 !important;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 999px;
            padding: 0.34rem 0.8rem;
            font-size: 0.82rem;
            font-weight: 600;
            transition: all 0.15s ease;
        }
        .nav-pill:hover {
            background: #EFF6FF;
            color: #1D4ED8 !important;
            border-color: #93C5FD;
        }
        .nav-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: #0F172A;
            color: #FFFFFF;
            border-radius: 999px;
            padding: 0.3rem 0.75rem;
            font-size: 0.76rem;
            font-weight: 700;
            white-space: nowrap;
        }
        /* Fluid responsive Hero Header */
        .hero-banner-shell {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 58%, #1D4ED8 100%);
            border: 1px solid #1E40AF;
            border-radius: 20px;
            padding: clamp(1.15rem, 2.4vw, 2rem);
            box-shadow: 0 18px 40px -20px rgba(30, 58, 138, 0.55);
            margin-bottom: 1.2rem;
            color: #FFFFFF;
        }
        .hero-title {
            font-size: clamp(1.55rem, 2.7vw, 2.45rem);
            font-weight: 800;
            line-height: 1.15;
            color: #FFFFFF;
            margin: 0 0 0.55rem 0;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            font-size: clamp(0.92rem, 1.12vw, 1.06rem);
            line-height: 1.6;
            color: #E2E8F0;
            margin: 0;
        }
        .hero-subtitle strong {
            color: #FFFFFF;
        }
        .section-banner {
            background: linear-gradient(90deg, #F8FAFC 0%, #EFF6FF 100%);
            border-left: 5px solid #2563EB;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.95rem 1.2rem;
            margin-bottom: 1rem;
        }
        .section-banner-title {
            font-size: clamp(1.08rem, 1.6vw, 1.42rem);
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.22rem 0;
        }
        .section-banner-sub {
            font-size: clamp(0.85rem, 1vw, 0.96rem);
            color: #475569;
            margin: 0;
        }
        /* Responsive auto-fit card grids */
        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 205px), 1fr));
            gap: 0.85rem;
            margin: 0.85rem 0 1.15rem 0;
        }
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 14px -8px rgba(15, 23, 42, 0.12);
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 22px -12px rgba(37, 99, 235, 0.24);
        }
        .kpi-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: clamp(1.2rem, 1.75vw, 1.55rem);
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-delta {
            font-size: 0.8rem;
            font-weight: 600;
            margin-top: 0.3rem;
        }
        .tone-blue { color: #2563EB; }
        .tone-green { color: #16A34A; }
        .tone-amber { color: #D97706; }
        .tone-slate { color: #475569; }
        .device-card-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr));
            gap: 1rem;
            margin: 0.75rem 0;
        }
        .device-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1rem;
            box-shadow: 0 6px 18px -10px rgba(15, 23, 42, 0.12);
            display: flex;
            flex-direction: column;
            gap: 0.5rem;
            transition: transform 0.16s ease, box-shadow 0.16s ease;
        }
        .device-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 24px -12px rgba(37, 99, 235, 0.22);
        }
        .device-card img {
            width: 100%;
            aspect-ratio: 4 / 3;
            object-fit: cover;
            border-radius: 12px;
            background: #F8FAFC;
        }
        .spec-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            margin-top: 0.25rem;
        }
        .spec-pill {
            display: inline-block;
            background: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 999px;
            padding: 0.18rem 0.6rem;
            font-size: 0.76rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .tier-badge {
            display: inline-block;
            background: #0F172A;
            color: #FFFFFF;
            border-radius: 8px;
            padding: 0.22rem 0.58rem;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        /* Studio Footer */
        .studio-footer {
            margin-top: 2rem;
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            color: #CBD5E1;
            border-radius: 18px;
            padding: clamp(1.25rem, 2.4vw, 1.9rem);
            border: 1px solid #334155;
        }
        .footer-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr));
            gap: 1.25rem;
            align-items: start;
        }
        .footer-title {
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.05rem;
            margin-bottom: 0.4rem;
        }
        .footer-heading {
            color: #93C5FD;
            font-weight: 700;
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }
        .footer-links {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .footer-link {
            display: inline-block;
            color: #E2E8F0 !important;
            text-decoration: none !important;
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 8px;
            padding: 0.28rem 0.65rem;
            font-size: 0.8rem;
            font-weight: 600;
        }
        .footer-link:hover {
            background: rgba(59, 130, 246, 0.28);
            border-color: #60A5FA;
        }
        .footer-bottom {
            margin-top: 1.1rem;
            padding-top: 0.85rem;
            border-top: 1px solid rgba(148, 163, 184, 0.22);
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.8rem;
            color: #94A3B8;
        }
        button[kind="primary"], button[kind="secondary"] {
            min-height: 44px;
        }
        img {
            max-width: 100%;
            height: auto;
        }
        @media (max-width: 767px) {
            [data-testid="stMainBlockContainer"],
            [data-testid="stAppViewContainer"] > .main .block-container,
            .main .block-container {
                padding-left: 0.7rem !important;
                padding-right: 0.7rem !important;
                padding-top: 3.1rem !important;
            }
            .studio-navbar {
                padding: 0.65rem 0.8rem;
                border-radius: 12px;
            }
            .hero-banner-shell {
                padding: 1rem;
                border-radius: 14px;
            }
            .kpi-grid {
                grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
                gap: 0.6rem;
            }
            .device-card-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """
    )


@lru_cache(maxsize=16)
def image_to_data_uri(image_key: str) -> str:
    """Load an optimized web thumbnail (or fallback PNG) from `assets/images` as a data URI."""
    png_path = IMAGE_ASSETS.get(image_key)
    if png_path is None:
        return ""
    web_jpg = png_path.parent / "web" / f"{png_path.stem}.jpg"
    if web_jpg.exists():
        encoded = base64.b64encode(web_jpg.read_bytes()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    if png_path.exists():
        encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return ""


def classify_device_image_key(
    price_usd: float,
    back_camera_mp: float = 50.0,
    ram_gb: float = 8.0,
    screen_size_in: float = 6.5,
    is_foldable: bool = False,
) -> str:
    """Choose the best matching studio device image key for a device specification."""
    if is_foldable or screen_size_in >= 7.2:
        return "foldable"
    if back_camera_mp >= 108 and price_usd >= 600:
        return "camerapro"
    if ram_gb >= 16 and price_usd >= 500:
        return "gaming"
    if price_usd >= 750:
        return "flagship"
    if price_usd >= 250:
        return "midrange"
    return "budget"


def get_device_image_path(image_key: str) -> Path | None:
    """Return an existing Path to a fast studio device image thumbnail or PNG."""
    png_path = IMAGE_ASSETS.get(image_key)
    if png_path is None:
        return None
    web_jpg = png_path.parent / "web" / f"{png_path.stem}.jpg"
    if web_jpg.exists():
        return web_jpg
    return png_path if png_path.exists() else None


def build_enriched_dataframe(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich cleaned smartphone records with Model Name, Processor, and 5-market prices."""
    raw_path = PROJECT_ROOT / "data" / "mobiles.csv"
    base = cleaned_df.copy()
    if not raw_path.exists():
        base["Model_Name"] = base["Company"] + " " + base["Launched_Year"].astype(str)
        base["Brand_Canonical"] = base["Company"].apply(lambda x: normalize_brand_label(x, True))
        base["Processor"] = "Unknown"
        base["Processor_Vendor"] = "Unknown"
        base["Back_Camera_Count"] = 3
        base["Back_Camera_Total_MP"] = base["Back_Camera_MP"]
        base["Is_Foldable"] = base["Screen_Size_in"] >= 7.2
        base["Price_Tier"] = base["Price_USD"].apply(assign_price_tier)
        return base

    try:
        raw_df = pd.read_csv(raw_path)
    except UnicodeDecodeError:
        raw_df = pd.read_csv(raw_path, encoding="latin1")

    # Apply the exact same cleaning filter logic so row alignment is exact
    parsed = pd.DataFrame(index=raw_df.index)
    parsed["Company"] = raw_df["Company Name"].str.strip()
    parsed["Weight_g"] = raw_df["Mobile Weight"].apply(extract_number)
    parsed["RAM_GB"] = raw_df["RAM"].apply(extract_number)
    parsed["Front_Camera_MP"] = raw_df["Front Camera"].apply(extract_number)
    parsed["Back_Camera_MP"] = raw_df["Back Camera"].apply(extract_number)
    parsed["Battery_mAh"] = raw_df["Battery Capacity"].apply(extract_number)
    parsed["Screen_Size_in"] = raw_df["Screen Size"].apply(extract_number)
    parsed["Launched_Year"] = pd.to_numeric(raw_df["Launched Year"], errors="coerce")
    parsed["Price_USD"] = raw_df["Launched Price (USA)"].apply(extract_number)

    valid = parsed.dropna()
    valid = valid[(valid["Price_USD"] >= 50) & (valid["Price_USD"] <= 3500)]
    sub = raw_df.loc[valid.index].copy().reset_index(drop=True)
    enriched = valid.reset_index(drop=True)
    enriched["Launched_Year"] = enriched["Launched_Year"].astype(int)

    enriched["Model_Name"] = sub["Model Name"].fillna("Smartphone").astype(str).str.strip()
    enriched["Brand_Canonical"] = enriched["Company"].apply(lambda x: normalize_brand_label(x, True))
    enriched["Processor"] = sub["Processor"].fillna("Unknown").astype(str).str.strip()
    enriched["Processor_Vendor"] = sub["Processor"].apply(classify_processor_vendor)

    cam_meta = sub["Back Camera"].apply(parse_camera_metadata)
    enriched["Back_Camera_Count"] = cam_meta.apply(lambda item: max(1, item[1]))
    enriched["Back_Camera_Total_MP"] = cam_meta.apply(
        lambda item: item[2] if item[2] is not None else 0.0
    )

    scr_meta = sub["Screen Size"].apply(parse_screen_metadata)
    enriched["Is_Foldable"] = scr_meta.apply(lambda item: bool(item[1]))
    enriched["Secondary_Screen_in"] = scr_meta.apply(lambda item: item[2])
    enriched["Price_Tier"] = enriched["Price_USD"].apply(assign_price_tier)

    # Regional local prices and USD equivalents
    regional_map = {
        "Price_PKR": ("Launched Price (Pakistan)", 278.0),
        "Price_INR": ("Launched Price (India)", 83.5),
        "Price_CNY": ("Launched Price (China)", 7.25),
        "Price_AED": ("Launched Price (Dubai)", 3.67),
    }
    for out_col, (raw_col, fx_rate) in regional_map.items():
        if raw_col in sub.columns:
            vals = sub[raw_col].apply(extract_number)
            enriched[out_col] = vals
            enriched[f"{out_col}_USD"] = (vals / fx_rate).round(2)

    enriched["Battery_Density_mAh_g"] = (
        enriched["Battery_mAh"] / enriched["Weight_g"].replace(0, np.nan)
    ).round(2)
    enriched["RAM_per_100_USD"] = (
        (enriched["RAM_GB"] / enriched["Price_USD"].replace(0, np.nan)) * 100.0
    ).round(3)
    enriched["Image_Key"] = enriched.apply(
        lambda row: classify_device_image_key(
            float(row["Price_USD"]),
            float(row["Back_Camera_MP"]),
            float(row["RAM_GB"]),
            float(row["Screen_Size_in"]),
            bool(row["Is_Foldable"]),
        ),
        axis=1,
    )
    return enriched


def render_section_banner(icon: str, title: str, subtitle: str, badge: str = "") -> None:
    """Render a consistent responsive banner header for a feature module."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    badge_html = (
        f'<span class="tier-badge" style="margin-left:0.5rem;">{html.escape(badge)}</span>'
        if badge
        else ""
    )
    st.html(
        f"""
        <div class="section-banner">
            <div class="section-banner-title">{icon} {safe_title}{badge_html}</div>
            <p class="section-banner-sub">{safe_sub}</p>
        </div>
        """
    )


def render_kpi_grid(cards: list[KpiCardSpec]) -> None:
    """Render a responsive auto-fit grid of KPI summary cards."""
    tone_map = {
        "blue": "tone-blue",
        "green": "tone-green",
        "amber": "tone-amber",
        "slate": "tone-slate",
    }
    card_blocks: list[str] = []
    for card in cards:
        tone_cls = tone_map.get(card.tone, "tone-blue")
        delta_html = (
            f'<div class="kpi-delta {tone_cls}">{html.escape(card.delta)}</div>'
            if card.delta
            else ""
        )
        caption_html = (
            f'<div style="font-size:0.74rem;color:#64748B;margin-top:0.2rem;">'
            f"{html.escape(card.caption)}</div>"
            if card.caption
            else ""
        )
        card_blocks.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label">{html.escape(card.label)}</div>'
            f'<div class="kpi-value">{html.escape(card.value)}</div>'
            f"{delta_html}{caption_html}</div>"
        )
    st.html(f'<div class="kpi-grid">{"".join(card_blocks)}</div>')


def render_device_visual_cards(
    rows: pd.DataFrame,
    usd_to_ghs: float = 11.89,
    max_cards: int = 8,
) -> None:
    """Render a responsive grid of visual smartphone cards with studio artwork."""
    subset = rows.head(max_cards)
    cards_html: list[str] = []
    for _, row in subset.iterrows():
        brand = str(row.get("Company", "Smartphone"))
        model_name = str(row.get("Model_Name", f"{brand} Device"))
        price_usd = float(row.get("Price_USD", 0.0))
        price_ghs = price_usd * usd_to_ghs
        ram = int(round(float(row.get("RAM_GB", 8))))
        cam = int(round(float(row.get("Back_Camera_MP", 50))))
        batt = int(round(float(row.get("Battery_mAh", 5000))))
        scr = float(row.get("Screen_Size_in", 6.5))
        tier = str(row.get("Price_Tier", assign_price_tier(price_usd)))
        img_key = str(
            row.get(
                "Image_Key",
                classify_device_image_key(
                    price_usd, cam, ram, scr, bool(row.get("Is_Foldable", False))
                ),
            )
        )
        uri = image_to_data_uri(img_key)
        img_tag = (
            f'<img src="{uri}" alt="{html.escape(model_name)}" />'
            if uri
            else '<div style="height:150px;background:#EFF6FF;border-radius:12px;"></div>'
        )
        accent = get_brand_color(brand)
        cards_html.append(
            f"""
            <div class="device-card">
                {img_tag}
                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                    <span class="tier-badge" style="background:{accent};">{html.escape(brand)}</span>
                    <span style="font-size:0.75rem;font-weight:700;color:#475569;">{html.escape(tier)}</span>
                </div>
                <div style="font-weight:700;font-size:1.0rem;color:#0F172A;line-height:1.25;">
                    {html.escape(model_name)}
                </div>
                <div style="font-size:1.05rem;font-weight:800;color:#1D4ED8;">
                    ${price_usd:,.0f} <span style="font-size:0.82rem;color:#64748B;font-weight:600;">(GH₵ {price_ghs:,.0f})</span>
                </div>
                <div class="spec-pill-row">
                    <span class="spec-pill">{ram}GB RAM</span>
                    <span class="spec-pill">{cam}MP Cam</span>
                    <span class="spec-pill">{batt}mAh</span>
                    <span class="spec-pill">{scr:.1f}"</span>
                </div>
            </div>
            """
        )
    st.html(f'<div class="device-card-grid">{"".join(cards_html)}</div>')


def build_phone_blueprint_svg(
    company: str,
    screen_size: float,
    weight_g: float,
    ram_gb: float,
    back_camera_mp: float,
    front_camera_mp: float,
    battery_mah: float,
    launched_year: int,
    price_usd: float | None = None,
) -> str:
    """Generate a live-scaled architectural SVG blueprint of the configured smartphone."""
    accent = get_brand_color(company)
    # Scale chassis height/width nicely around 6.5 inches baseline
    scale_factor = max(0.84, min(1.16, screen_size / 6.5))
    phone_w = round(108.0 * scale_factor, 1)
    phone_h = round(212.0 * scale_factor, 1)
    front_x = 38.0
    back_x = front_x + phone_w + 34.0
    top_y = round(34.0 + (220.0 - phone_h) * 0.5, 1)

    lens_count = 1 if back_camera_mp < 16 else (2 if back_camera_mp < 48 else (3 if back_camera_mp < 108 else 4))
    lens_circles: list[str] = []
    for idx in range(lens_count):
        lx = back_x + 22.0 + (idx % 2) * 24.0
        ly = top_y + 24.0 + (idx // 2) * 24.0
        lens_circles.append(
            f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="9" fill="#0F172A" stroke="#64748B" stroke-width="2"/>'
            f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="4.2" fill="{accent}" opacity="0.85"/>'
        )

    battery_ratio = max(0.25, min(1.0, battery_mah / 7000.0))
    batt_w = round((phone_w - 28.0) * battery_ratio, 1)
    price_text = f"${price_usd:,.0f}" if price_usd is not None else "Live Estimate"
    safe_brand = html.escape(company)

    svg = f"""<svg viewBox="0 0 640 298" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Dynamic Smartphone Blueprint">
      <defs>
        <linearGradient id="screenGrad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#EFF6FF"/>
          <stop offset="55%" stop-color="{accent}" stop-opacity="0.28"/>
          <stop offset="100%" stop-color="#DBEAFE"/>
        </linearGradient>
        <linearGradient id="chassisGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#F8FAFC"/>
          <stop offset="100%" stop-color="#E2E8F0"/>
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="640" height="298" rx="14" fill="#F8FAFC"/>
      <path d="M 0 70 H 640 M 0 140 H 640 M 0 210 H 640 M 160 0 V 298 M 320 0 V 298 M 480 0 V 298"
            stroke="#E2E8F0" stroke-width="1" stroke-dasharray="4 4"/>
      <rect x="{front_x:.1f}" y="{top_y:.1f}" width="{phone_w:.1f}" height="{phone_h:.1f}"
            rx="18" fill="#0F172A" stroke="#334155" stroke-width="2.5"/>
      <rect x="{front_x + 5:.1f}" y="{top_y + 5:.1f}" width="{phone_w - 10:.1f}" height="{phone_h - 10:.1f}"
            rx="14" fill="url(#screenGrad)"/>
      <circle cx="{front_x + phone_w/2:.1f}" cy="{top_y + 15:.1f}" r="3.6" fill="#0F172A"/>
      <text x="{front_x + phone_w/2:.1f}" y="{top_y + phone_h*0.44:.1f}" text-anchor="middle"
            font-family="Segoe UI, sans-serif" font-size="14" font-weight="700" fill="#0F172A">{screen_size:.1f}" OLED</text>
      <text x="{front_x + phone_w/2:.1f}" y="{top_y + phone_h*0.54:.1f}" text-anchor="middle"
            font-family="Segoe UI, sans-serif" font-size="11" fill="#475569">{int(front_camera_mp)}MP Selfie</text>
      <text x="{front_x + phone_w/2:.1f}" y="{top_y + phone_h + 19:.1f}" text-anchor="middle"
            font-family="Segoe UI, sans-serif" font-size="11" font-weight="700" fill="#475569">FRONT VIEW</text>
      <rect x="{back_x:.1f}" y="{top_y:.1f}" width="{phone_w:.1f}" height="{phone_h:.1f}"
            rx="18" fill="url(#chassisGrad)" stroke="#94A3B8" stroke-width="2"/>
      <rect x="{back_x + 10:.1f}" y="{top_y + 12:.1f}" width="50" height="{30 if lens_count <= 2 else 52}"
            rx="10" fill="#CBD5E1" stroke="#94A3B8" stroke-width="1.2"/>
      {"".join(lens_circles)}
      <rect x="{back_x + 14:.1f}" y="{top_y + phone_h*0.52:.1f}" width="{phone_w - 28:.1f}" height="28"
            rx="6" fill="#FFFFFF" stroke="#94A3B8" stroke-width="1.2"/>
      <rect x="{back_x + 14:.1f}" y="{top_y + phone_h*0.52:.1f}" width="{batt_w:.1f}" height="28"
            rx="6" fill="{accent}" opacity="0.82"/>
      <text x="{back_x + phone_w/2:.1f}" y="{top_y + phone_h*0.52 + 18:.1f}" text-anchor="middle"
            font-family="Segoe UI, sans-serif" font-size="10.5" font-weight="700" fill="#0F172A">{int(battery_mah)} mAh</text>
      <text x="{back_x + phone_w/2:.1f}" y="{top_y + phone_h*0.82:.1f}" text-anchor="middle"
            font-family="Segoe UI, sans-serif" font-size="12" font-weight="700" fill="#334155">{safe_brand}</text>
      <text x="{back_x + phone_w/2:.1f}" y="{top_y + phone_h + 19:.1f}" text-anchor="middle"
            font-family="Segoe UI, sans-serif" font-size="11" font-weight="700" fill="#475569">REAR HARDWARE</text>
      <rect x="360" y="28" width="256" height="236" rx="14" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.5"/>
      <text x="380" y="56" font-family="Segoe UI, sans-serif" font-size="13" font-weight="800" fill="{accent}">HARDWARE TELEMETRY</text>
      <text x="380" y="84" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Brand / Year: <tspan font-weight="700">{safe_brand} ({launched_year})</tspan></text>
      <text x="380" y="110" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Memory Pool: <tspan font-weight="700">{int(ram_gb)} GB RAM</tspan></text>
      <text x="380" y="136" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Rear Optics: <tspan font-weight="700">{int(back_camera_mp)} MP ({lens_count}-Lens)</tspan></text>
      <text x="380" y="162" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Battery Cell: <tspan font-weight="700">{int(battery_mah)} mAh</tspan></text>
      <text x="380" y="188" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Mass / Frame: <tspan font-weight="700">{int(weight_g)} g | {screen_size:.1f}"</tspan></text>
      <rect x="380" y="206" width="216" height="40" rx="9" fill="#EFF6FF" stroke="#BFDBFE"/>
      <text x="488" y="231" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="14" font-weight="800" fill="#1D4ED8">{price_text}</text>
    </svg>"""
    return svg.strip()


def build_price_gauge_svg(price_usd: float, usd_to_ghs: float = 11.89) -> str:
    """Render an interactive SVG semicircle gauge mapping price across market tiers."""
    clamped = max(50.0, min(2000.0, float(price_usd)))
    ratio = (clamped - 50.0) / 1950.0
    angle_deg = 180.0 * (1.0 - ratio)
    rad = math.radians(angle_deg)
    cx, cy, radius = 160.0, 145.0, 108.0
    nx = cx + (radius - 16.0) * math.cos(rad)
    ny = cy - (radius - 16.0) * math.sin(rad)
    tier = assign_price_tier(price_usd)
    ghs = price_usd * usd_to_ghs

    return f"""<svg viewBox="0 0 320 185" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Market Tier Gauge">
      <rect x="0" y="0" width="320" height="185" rx="14" fill="#FFFFFF"/>
      <path d="M 52 145 A 108 108 0 0 1 268 145" fill="none" stroke="#E2E8F0" stroke-width="20" stroke-linecap="round"/>
      <path d="M 52 145 A 108 108 0 0 1 118 45" fill="none" stroke="#16A34A" stroke-width="20" stroke-linecap="round"/>
      <path d="M 118 45 A 108 108 0 0 1 205 47" fill="none" stroke="#2563EB" stroke-width="20"/>
      <path d="M 205 47 A 108 108 0 0 1 268 145" fill="none" stroke="#7C3AED" stroke-width="20" stroke-linecap="round"/>
      <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#0F172A" stroke-width="4" stroke-linecap="round"/>
      <circle cx="{cx}" cy="{cy}" r="7" fill="#0F172A"/>
      <text x="160" y="114" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="18" font-weight="800" fill="#0F172A">${price_usd:,.0f}</text>
      <text x="160" y="133" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="700" fill="#2563EB">GH₵ {ghs:,.0f} • {html.escape(tier)}</text>
      <text x="48" y="168" font-family="Segoe UI, sans-serif" font-size="10" fill="#64748B">$50</text>
      <text x="160" y="172" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="10" fill="#64748B">Market Positioning</text>
      <text x="272" y="168" text-anchor="end" font-family="Segoe UI, sans-serif" font-size="10" fill="#64748B">$2,000+</text>
    </svg>""".strip()


def build_camera_array_svg(back_mp: float, front_mp: float, lens_count: int = 3) -> str:
    """Render an optical sensor schematic comparing rear multi-lens and selfie hardware."""
    lenses = max(1, min(4, int(lens_count)))
    circles: list[str] = []
    positions = [(78, 72), (132, 72), (78, 126), (132, 126)]
    for i in range(lenses):
        x, y = positions[i]
        ring_r = 22 if i == 0 else 17
        circles.append(
            f'<circle cx="{x}" cy="{y}" r="{ring_r}" fill="#0F172A" stroke="#60A5FA" stroke-width="2.5"/>'
            f'<circle cx="{x}" cy="{y}" r="{ring_r * 0.48:.1f}" fill="#1E3A8A"/>'
            f'<circle cx="{x - 4}" cy="{y - 4}" r="3" fill="#93C5FD" opacity="0.8"/>'
        )
    return f"""<svg viewBox="0 0 420 190" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Camera Array Diagram">
      <rect x="0" y="0" width="420" height="190" rx="14" fill="#FFFFFF"/>
      <rect x="26" y="20" width="158" height="150" rx="22" fill="#F1F5F9" stroke="#94A3B8" stroke-width="2"/>
      {"".join(circles)}
      <text x="206" y="54" font-family="Segoe UI, sans-serif" font-size="13" font-weight="800" fill="#1D4ED8">OPTICAL SENSOR MODULE</text>
      <text x="206" y="84" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Primary Rear Sensor: <tspan font-weight="700">{int(back_mp)} MP</tspan></text>
      <text x="206" y="108" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Array Topology: <tspan font-weight="700">{lenses}-Lens System</tspan></text>
      <text x="206" y="132" font-family="Segoe UI, sans-serif" font-size="12" fill="#0F172A">Front Selfie Optics: <tspan font-weight="700">{int(front_mp)} MP</tspan></text>
      <text x="206" y="156" font-family="Segoe UI, sans-serif" font-size="11" fill="#64748B">Rear/Front Ratio: {back_mp / max(front_mp, 1.0):.1f}x</text>
    </svg>""".strip()


def build_battery_cutaway_svg(battery_mah: float, weight_g: float, screen_in: float) -> str:
    """Render an interactive SVG battery cutaway with estimated screen-on endurance."""
    pct = max(0.15, min(1.0, battery_mah / 7000.0))
    fill_w = round(210.0 * pct, 1)
    wh = round((battery_mah * 3.85) / 1000.0, 1)
    est_sot = round((battery_mah / max(400.0, screen_in * 92.0)), 1)
    color = "#16A34A" if battery_mah >= 5000 else ("#2563EB" if battery_mah >= 4000 else "#D97706")
    return f"""<svg viewBox="0 0 460 155" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Battery Endurance Cutaway">
      <rect x="0" y="0" width="460" height="155" rx="14" fill="#FFFFFF"/>
      <rect x="24" y="34" width="222" height="84" rx="12" fill="#FFFFFF" stroke="#334155" stroke-width="2.5"/>
      <rect x="246" y="58" width="10" height="36" rx="3" fill="#334155"/>
      <rect x="30" y="40" width="{fill_w}" height="72" rx="8" fill="{color}" opacity="0.88"/>
      <text x="135" y="83" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="18" font-weight="800" fill="#0F172A">{int(battery_mah)} mAh</text>
      <text x="278" y="50" font-family="Segoe UI, sans-serif" font-size="12.5" font-weight="800" fill="#1D4ED8">CELL &amp; ENDURANCE</text>
      <text x="278" y="75" font-family="Segoe UI, sans-serif" font-size="11.5" fill="#0F172A">Energy Pack: <tspan font-weight="700">{wh} Wh</tspan></text>
      <text x="278" y="96" font-family="Segoe UI, sans-serif" font-size="11.5" fill="#0F172A">Est. Screen-On: <tspan font-weight="700">~{est_sot} hrs</tspan></text>
      <text x="278" y="117" font-family="Segoe UI, sans-serif" font-size="11.5" fill="#0F172A">Density: <tspan font-weight="700">{battery_mah / max(weight_g, 1.0):.1f} mAh/g</tspan></text>
    </svg>""".strip()


def build_radar_chart_svg(
    series: list[dict[str, Any]],
    axes_labels: list[str],
) -> str:
    """Generate a crisp multi-series normalized SVG radar overlay chart (0..1 values)."""
    n_axes = len(axes_labels)
    if n_axes < 3:
        return ""
    cx, cy, max_r = 180.0, 145.0, 96.0
    palette = ["#2563EB", "#DC2626", "#16A34A", "#D97706"]

    rings: list[str] = []
    for ring_pct in (0.25, 0.5, 0.75, 1.0):
        pts = []
        for idx in range(n_axes):
            ang = -math.pi / 2 + (2 * math.pi * idx / n_axes)
            r = max_r * ring_pct
            pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
        rings.append(f'<polygon points="{" ".join(pts)}" fill="none" stroke="#E2E8F0" stroke-width="1.2"/>')

    spokes: list[str] = []
    for idx, label in enumerate(axes_labels):
        ang = -math.pi / 2 + (2 * math.pi * idx / n_axes)
        ex = cx + max_r * math.cos(ang)
        ey = cy + max_r * math.sin(ang)
        lx = cx + (max_r + 22) * math.cos(ang)
        ly = cy + (max_r + 22) * math.sin(ang)
        spokes.append(f'<line x1="{cx}" y1="{cy}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#CBD5E1" stroke-width="1"/>')
        spokes.append(
            f'<text x="{lx:.1f}" y="{ly + 4:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, sans-serif" font-size="10.5" font-weight="700" fill="#334155">'
            f"{html.escape(label)}</text>"
        )

    polygons: list[str] = []
    legends: list[str] = []
    for s_idx, item in enumerate(series[:4]):
        color = palette[s_idx % len(palette)]
        vals = item.get("values", [])
        pts = []
        for idx in range(n_axes):
            val = max(0.05, min(1.0, float(vals[idx]) if idx < len(vals) else 0.5))
            ang = -math.pi / 2 + (2 * math.pi * idx / n_axes)
            r = max_r * val
            pts.append(f"{cx + r * math.cos(ang):.1f},{cy + r * math.sin(ang):.1f}")
        polygons.append(
            f'<polygon points="{" ".join(pts)}" fill="{color}" fill-opacity="0.16" '
            f'stroke="{color}" stroke-width="2.4"/>'
        )
        ly = 42 + s_idx * 24
        legends.append(
            f'<rect x="346" y="{ly - 10}" width="12" height="12" rx="3" fill="{color}"/>'
            f'<text x="364" y="{ly}" font-family="Segoe UI, sans-serif" font-size="11.5" '
            f'font-weight="600" fill="#0F172A">{html.escape(str(item.get("name", "Item"))[:24])}</text>'
        )

    return f"""<svg viewBox="0 0 540 295" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Normalized Radar Chart">
      <rect x="0" y="0" width="540" height="295" rx="14" fill="#FFFFFF"/>
      {"".join(rings)}
      {"".join(spokes)}
      {"".join(polygons)}
      {"".join(legends)}
    </svg>""".strip()


def format_currency(amount_usd: float, currency_code: str, custom_ghs_rate: float = 11.89) -> str:
    """Format a USD amount into any supported target currency string."""
    symbol, rate, _ = MULTI_CURRENCY_RATES.get(currency_code, ("$", 1.0, "US Dollar"))
    if currency_code == "GHS":
        rate = custom_ghs_rate
    converted = amount_usd * rate
    return f"{symbol}{converted:,.2f}"


def build_ergonomics_scale_svg(screen_in: float, weight_g: float) -> str:
    """Render a relative physical footprint SVG comparing user's device against form classes."""
    classes = [
        ("Compact", 5.8, "#16A34A", 36),
        ("Standard", 6.4, "#2563EB", 142),
        ("Phablet", 6.8, "#7C3AED", 256),
        ("Your Config", screen_in, "#DC2626", 376),
    ]
    shapes: list[str] = []
    for label, scr, color, x_pos in classes:
        scale = max(0.7, min(1.25, scr / 6.5))
        w = round(58.0 * scale, 1)
        h = round(118.0 * scale, 1)
        y_pos = round(170.0 - h, 1)
        shapes.append(
            f'<rect x="{x_pos}" y="{y_pos}" width="{w}" height="{h}" rx="10" '
            f'fill="{color}" fill-opacity="0.14" stroke="{color}" stroke-width="2.2"/>'
            f'<text x="{x_pos + w/2:.1f}" y="{y_pos + h/2:.1f}" text-anchor="middle" '
            f'font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="800" fill="{color}">{scr:.1f}"</text>'
            f'<text x="{x_pos + w/2:.1f}" y="192" text-anchor="middle" '
            f'font-family="Segoe UI, sans-serif" font-size="11" font-weight="700" fill="#334155">{html.escape(label)}</text>'
        )
    comfort = "One-Hand Friendly" if screen_in <= 6.2 and weight_g <= 185 else (
        "Balanced Everyday" if screen_in <= 6.7 and weight_g <= 215 else "Two-Hand / Large Canvas"
    )
    return f"""<svg viewBox="0 0 500 220" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Scale Footprint Comparison">
      <rect x="0" y="0" width="500" height="220" rx="14" fill="#FFFFFF"/>
      <line x1="20" y1="170" x2="480" y2="170" stroke="#CBD5E1" stroke-width="1.5"/>
      {"".join(shapes)}
      <text x="250" y="212" text-anchor="middle" font-family="Segoe UI, sans-serif" font-size="11.5" font-weight="700" fill="#1D4ED8">
        Ergonomic Class: {html.escape(comfort)} ({int(weight_g)}g)
      </text>
    </svg>""".strip()


def compute_normalized_radar_values(row: pd.Series | dict[str, Any], df: pd.DataFrame) -> list[float]:
    """Normalize key hardware specs into [0.1, 1.0] bounds relative to dataset range."""
    cols = ["RAM_GB", "Back_Camera_MP", "Front_Camera_MP", "Battery_mAh", "Screen_Size_in", "Price_USD"]
    vals: list[float] = []
    for col in cols:
        col_min = float(df[col].min())
        col_max = float(df[col].max())
        raw_val = float(row.get(col, col_min))
        span = max(col_max - col_min, 1e-6)
        norm = (raw_val - col_min) / span
        vals.append(round(max(0.1, min(1.0, norm)), 3))
    return vals


def render_svg_card(
    svg_xml: str,
    title: str = "",
    caption: str = "",
    alt: str = "Smartphone Architecture Visual",
) -> None:
    """Render standalone SVG markup safely via native st.image inside a bordered card."""
    clean_svg = svg_xml.strip()
    start = clean_svg.find("<svg")
    end = clean_svg.rfind("</svg>")
    if start != -1 and end != -1:
        clean_svg = clean_svg[start : end + len("</svg>")]
    with st.container(border=True):
        if title:
            st.markdown(f"**{title}**")
        st.image(clean_svg, caption=caption or None, width="stretch")


def render_top_navbar(usd_to_ghs: float, is_live: bool) -> None:
    """Render the responsive top navigation bar with section anchors and FX telemetry."""
    dot = "🟢" if is_live else "🟡"
    fx_label = f"{dot} 1 USD = {usd_to_ghs:.2f} GHS"
    st.html(
        f"""
        <header id="sec-top" class="studio-navbar">
            <div class="nav-brand">
                <span>📱 PhoneValuate AI</span>
                <span class="nav-brand-tag">STUDIO UI</span>
            </div>
            <nav class="nav-links" aria-label="Primary section navigation">
                <a class="nav-pill" href="#sec-overview">Overview</a>
                <a class="nav-pill" href="#sec-predictor">Price Predictor</a>
                <a class="nav-pill" href="#sec-diagnostics">Hardware Visuals</a>
                <a class="nav-pill" href="#sec-gallery">Studio Gallery</a>
                <a class="nav-pill" href="#sec-catalog">Catalog Browser</a>
            </nav>
            <div class="nav-status-pill">{html.escape(fx_label)}</div>
        </header>
        """
    )


def render_app_footer(
    total_models: int,
    total_brands: int,
    usd_to_ghs: float,
    is_live: bool,
) -> None:
    """Render a responsive executive footer with quick links and telemetry summary."""
    fx_text = (
        f"🟢 Live ExchangeRate-API (1 USD = {usd_to_ghs:.2f} GHS)"
        if is_live
        else f"🟡 Offline Fallback FX (1 USD = {usd_to_ghs:.2f} GHS)"
    )
    st.html(
        f"""
        <footer class="studio-footer">
            <div class="footer-grid">
                <div>
                    <div class="footer-title">📱 Smartphone Price Predictor &amp; Studio</div>
                    <div style="font-size:0.86rem;line-height:1.55;color:#CBD5E1;">
                        Random Forest launch valuation engine built on cleaned smartphone hardware specifications,
                        dual USD/GH₵ currency intelligence, and interactive device visuals.
                    </div>
                </div>
                <div>
                    <div class="footer-heading">Quick Section Navigation</div>
                    <div class="footer-links">
                        <a class="footer-link" href="#sec-top">⬆ Top</a>
                        <a class="footer-link" href="#sec-predictor">⚡ Predictor</a>
                        <a class="footer-link" href="#sec-diagnostics">🧬 Hardware Visuals</a>
                        <a class="footer-link" href="#sec-gallery">🖼️ Studio Gallery</a>
                        <a class="footer-link" href="#sec-catalog">📱 Catalog</a>
                    </div>
                </div>
                <div>
                    <div class="footer-heading">Pipeline &amp; FX Telemetry</div>
                    <div style="font-size:0.84rem;line-height:1.65;color:#E2E8F0;">
                        <div>• Holdout Accuracy: <strong>R² = 0.9005</strong> (±$90 MAE)</div>
                        <div>• Verified Catalog: <strong>{total_models:,}</strong> phones across <strong>{total_brands}</strong> brands</div>
                        <div>• Currency Feed: {html.escape(fx_text)}</div>
                    </div>
                </div>
            </div>
            <div class="footer-bottom">
                <span>Responsive Multi-Device Layout • Desktop, Laptop, Tablet &amp; Smartphone</span>
                <span>Powered by Scikit-Learn &amp; Streamlit</span>
            </div>
        </footer>
        """
    )


def render_callout_panel(title: str, body: str, tone: str = "blue") -> None:
    """Render a styled responsive callout panel with subtle border highlight."""
    palette = {
        "blue": ("#EFF6FF", "#BFDBFE", "#1E3A8A"),
        "green": ("#F0FDF4", "#BBF7D0", "#14532D"),
        "amber": ("#FFFBEB", "#FDE68A", "#78350F"),
        "slate": ("#F8FAFC", "#E2E8F0", "#0F172A"),
    }
    bg, border, fg = palette.get(tone, palette["blue"])
    st.html(
        f"""
        <div style="background:{bg};border:1px solid {border};border-radius:12px;padding:0.9rem 1.05rem;margin:0.5rem 0;">
            <div style="font-weight:700;font-size:0.98rem;color:{fg};margin-bottom:0.25rem;">{html.escape(title)}</div>
            <div style="font-size:0.9rem;color:#334155;line-height:1.5;white-space:pre-line;">{html.escape(body)}</div>
        </div>
        """
    )


def clamp_value(value: Any, min_val: float | int, max_val: float | int, cast: type = float) -> float | int:
    """Safely convert and clamp numeric defaults inside widget [min_val, max_val] bounds."""
    try:
        numeric = float(value)
        if not math.isfinite(numeric):
            numeric = float(min_val)
    except (TypeError, ValueError):
        numeric = float(min_val)
    bounded = max(float(min_val), min(float(max_val), numeric))
    return int(round(bounded)) if cast is int else round(bounded, 4)


def build_prediction_input_frame(
    company: str,
    weight_g: float,
    ram_gb: float,
    front_camera: float,
    back_camera: float,
    battery_mah: float,
    screen_size: float,
    launched_year: int,
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the trained scikit-learn pipeline schema."""
    return pd.DataFrame(
        [
            {
                "Company": str(company),
                "Weight_g": float(weight_g),
                "RAM_GB": float(ram_gb),
                "Front_Camera_MP": float(front_camera),
                "Back_Camera_MP": float(back_camera),
                "Battery_mAh": float(battery_mah),
                "Screen_Size_in": float(screen_size),
                "Launched_Year": int(launched_year),
            }
        ]
    )
