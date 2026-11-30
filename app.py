"""Smartphone Price Predictor & Studio Dashboard (Responsive Wide Edition).

Full-width Streamlit application designed to adapt smoothly across desktop monitors,
laptops, tablets, and mobile screens. Preserves live ExchangeRate-API USD-to-GHS
conversion with an 11.89 offline fallback, the Random Forest prediction pipeline,
bespoke device illustrations, interactive SVG hardware visuals, and visual catalogs.
"""

from __future__ import annotations

import html
from typing import Any

import altair as alt
import joblib
import pandas as pd
import requests
import streamlit as st

from clean_data import assign_price_tier
from train_model import extract_grouped_feature_importance
from ui_components import (
    MULTI_CURRENCY_RATES,
    KpiCardSpec,
    PROJECT_ROOT,
    build_battery_cutaway_svg,
    build_camera_array_svg,
    build_enriched_dataframe,
    build_ergonomics_scale_svg,
    build_phone_blueprint_svg,
    build_prediction_input_frame,
    build_price_gauge_svg,
    build_radar_chart_svg,
    classify_device_image_key,
    compute_normalized_radar_values,
    format_currency,
    get_device_image_path,
    image_to_data_uri,
    inject_responsive_css,
    render_app_footer,
    render_callout_panel,
    render_device_visual_cards,
    render_kpi_grid,
    render_section_banner,
    render_svg_card,
    render_top_navbar,
)

st.set_page_config(
    page_title="Smartphone Price Predictor & Studio",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_responsive_css()

FALLBACK_RATE = 11.89  # Offline fallback (1 USD to GHS)

STUDIO_ARTWORK_SHOWCASE: list[tuple[str, str, str]] = [
    (
        "flagship",
        "Pro Flagship Chassis",
        "Titanium and sculpted glass tier with 12GB+ RAM, flagship silicon, and OLED panels.",
    ),
    (
        "foldable",
        "Dual-Display Foldable",
        "7.2\"+ collapsible inner glass architecture built for ultra-premium multitasking.",
    ),
    (
        "camerapro",
        "Periscope Camera Pro",
        "108MP–200MP flagship imaging arrays with multi-lens computational optics.",
    ),
    (
        "gaming",
        "Performance & Endurance",
        "High-capacity 5,800mAh+ cells paired with high-memory thermal frames.",
    ),
    (
        "midrange",
        "Mainstream Everyday",
        "Balanced 6GB–8GB daily devices anchoring the $250–$699 global sweet spot.",
    ),
    (
        "budget",
        "Value Essential Tier",
        "Accessible under-$250 smartphones focused on battery endurance and affordability.",
    ),
    (
        "hero",
        "Studio Flagship Lineup",
        "Multi-device flagship hardware banner highlighting modern industrial design.",
    ),
    (
        "exploded",
        "Exploded Hardware Internals",
        "Internal stack spanning OLED glass, chassis frame, battery pack, SoC, and optics.",
    ),
]


@st.cache_resource
def load_model():
    """Load the serialized scikit-learn price prediction pipeline."""
    return joblib.load(PROJECT_ROOT / "models" / "price_predictor.joblib")


@st.cache_data
def load_data():
    """Load the cleaned smartphone catalog used for UI ranges and visuals."""
    return pd.read_csv(PROJECT_ROOT / "data" / "cleaned_mobiles.csv")


@st.cache_data
def load_enriched_data(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    """Enrich cleaned rows with Model Name, Processor, regional prices, and studio tags."""
    return build_enriched_dataframe(cleaned_df)


@st.cache_data(ttl=3600)  # Cache for 1 hour so slider moves don't re-call the API
def get_usd_to_ghs_rate():
    """Fetch live USD-to-GHS exchange rate from ExchangeRate-API with offline fallback."""
    url = "https://open.er-api.com/v6/latest/USD"
    try:
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        rate = response.json()["rates"]["GHS"]
        return round(float(rate), 2), True
    except Exception:
        return FALLBACK_RATE, False


def _initialize_session_state(df: pd.DataFrame, model: Any) -> None:
    """Ensure active hardware configuration exists cleanly in session state."""
    if "last_predicted_usd" not in st.session_state:
        default_brand = sorted(df["Company"].unique())[0]
        default_in = build_prediction_input_frame(
            company=default_brand,
            weight_g=195.0,
            ram_gb=8.0,
            front_camera=16.0,
            back_camera=50.0,
            battery_mah=5000.0,
            screen_size=6.5,
            launched_year=2024,
        )
        st.session_state["last_predicted_usd"] = float(model.predict(default_in)[0])
    if "active_config" not in st.session_state:
        st.session_state["active_config"] = {
            "company": sorted(df["Company"].unique())[0],
            "weight_g": 195.0,
            "ram_gb": 8.0,
            "front_camera": 16.0,
            "back_camera": 50.0,
            "battery_mah": 5000.0,
            "screen_size": 6.5,
            "launched_year": 2024,
            "predicted_usd": st.session_state["last_predicted_usd"],
        }


def render_hero_header(
    enriched_df: pd.DataFrame,
    usd_to_ghs: float,
    is_live: bool,
) -> None:
    """Render the full-width responsive studio hero banner with bespoke device artwork."""
    hero_uri = image_to_data_uri("hero")
    fx_badge = (
        f"🟢 Live FX: 1 USD = {usd_to_ghs:.2f} GHS"
        if is_live
        else f"🟡 Fallback FX: 1 USD = {usd_to_ghs:.2f} GHS"
    )
    img_block = (
        f'<img src="{hero_uri}" alt="Smartphone Studio Lineup" '
        f'style="width:100%;max-height:245px;object-fit:cover;border-radius:14px;'
        f'box-shadow:0 12px 28px -16px rgba(15,23,42,0.35);" />'
        if hero_uri
        else ""
    )

    st.html(
        f"""
        <div id="sec-overview" class="section-anchor"></div>
        <div class="hero-banner-shell">
            <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:1.4rem;align-items:center;">
                <div>
                    <div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.75rem;">
                        <span class="tier-badge" style="background:#3B82F6;">RANDOM FOREST R² = 0.90</span>
                        <span class="tier-badge" style="background:#0F172A;border:1px solid rgba(255,255,255,0.2);">FULL-WIDTH STUDIO UI</span>
                        <span class="tier-badge" style="background:#059669;">{html.escape(fx_badge)}</span>
                    </div>
                    <h1 class="hero-title">📱 Smartphone Price Predictor &amp; Studio</h1>
                    <p class="hero-subtitle">
                        Predict launch valuations in USD and Ghana Cedis (GH₵) with a trained Random Forest ML pipeline
                        spanning <strong>{len(enriched_df):,}</strong> real smartphones and
                        <strong>{enriched_df['Brand_Canonical'].nunique()}</strong> brands—complete with live architectural blueprints, visual device cards, and multi-device responsiveness.
                    </p>
                </div>
                <div>{img_block}</div>
            </div>
        </div>
        """
    )


def render_sidebar_studio_panel(
    enriched_df: pd.DataFrame,
    usd_to_ghs: float,
    is_live: bool,
) -> None:
    """Render concise sidebar telemetry, active hardware quote, and quick FX snapshot."""
    with st.sidebar:
        st.markdown("### 📱 Studio Overview")
        cfg = st.session_state.get("active_config", {})
        est_usd = float(cfg.get("predicted_usd", 550.0))
        effective_fx = float(st.session_state.get("home_usd_to_ghs", usd_to_ghs))

        render_callout_panel(
            "Active Hardware Quote",
            (
                f"{cfg.get('company', 'Apple')} ({cfg.get('launched_year', 2024)})\n"
                f"{int(cfg.get('ram_gb', 8))}GB RAM • {int(cfg.get('back_camera', 50))}MP • "
                f"{int(cfg.get('battery_mah', 5000))}mAh • {float(cfg.get('screen_size', 6.5)):.1f}\"\n"
                f"${est_usd:,.2f} | GH₵ {est_usd * effective_fx:,.2f}"
            ),
            tone="blue",
        )

        side_img = get_device_image_path(
            classify_device_image_key(
                est_usd,
                float(cfg.get("back_camera", 50)),
                float(cfg.get("ram_gb", 8)),
                float(cfg.get("screen_size", 6.5)),
                float(cfg.get("screen_size", 6.5)) >= 7.2,
            )
        )
        if side_img is not None:
            st.image(
                str(side_img),
                caption=f"Matched Archetype: {assign_price_tier(est_usd)}",
                width="stretch",
            )

        st.divider()
        st.markdown("#### Quick FX Equivalency")
        fx_rows = [
            {
                "Currency": code,
                "Estimate": format_currency(est_usd, code, custom_ghs_rate=effective_fx),
            }
            for code in ("USD", "GHS", "EUR", "GBP", "NGN", "INR")
            if code in MULTI_CURRENCY_RATES
        ]
        st.dataframe(pd.DataFrame(fx_rows), width="stretch", hide_index=True)

        st.caption(
            f"{'🟢 Live FX API active' if is_live else '🟡 Offline fallback FX'} "
            f"• {len(enriched_df)} phones • Responsive UI"
        )


def render_predictor_section(
    model: Any,
    df: pd.DataFrame,
    enriched_df: pd.DataFrame,
    fetched_rate: float,
    is_live: bool,
) -> tuple[float, dict[str, Any]]:
    """Render the wide-layout Price Predictor with live SVG blueprint, gauge, and device artwork."""
    st.html('<div id="sec-predictor" class="section-anchor"></div>')
    render_section_banner(
        "⚡",
        "AI Launch Price Predictor & Live Hardware Blueprint",
        "Configure hardware parameters on the left to inspect real-time architectural schematics, USD/GHS valuations, and studio imagery.",
        badge="Live ML Inference",
    )

    col_left, col_right = st.columns([1.05, 1.35], gap="large")
    with col_left, st.container(border=True):
        st.markdown("##### Hardware Specifications")
        col1, col2 = st.columns(2)
        with col1:
            company = st.selectbox("Brand", sorted(df["Company"].unique()), key="home_company")
            ram_gb = st.slider("RAM (GB)", min_value=2, max_value=24, value=8, step=2, key="home_ram")
            battery_mah = st.slider(
                "Battery Capacity (mAh)", min_value=2000, max_value=7000, value=5000, step=100, key="home_batt"
            )
            screen_size = st.slider(
                "Screen Size (inches)", min_value=4.5, max_value=8.0, value=6.5, step=0.1, key="home_screen"
            )

        with col2:
            launched_year = st.slider(
                "Launch Year", min_value=2018, max_value=2026, value=2024, step=1, key="home_year"
            )
            back_camera = st.slider(
                "Back Camera (MP)", min_value=8, max_value=200, value=50, step=2, key="home_backcam"
            )
            front_camera = st.slider(
                "Front Camera (MP)", min_value=5, max_value=60, value=16, step=1, key="home_frontcam"
            )
            weight_g = st.slider(
                "Weight (grams)", min_value=120, max_value=300, value=195, step=5, key="home_weight"
            )

        st.divider()

        # Editable exchange rate so users can adjust for local market rates
        usd_to_ghs = st.number_input(
            "Exchange Rate (1 USD to GHS)",
            min_value=1.0,
            max_value=50.0,
            value=fetched_rate,
            step=0.10,
            key="home_usd_to_ghs",
        )

        if is_live:
            st.caption(
                f"🟢 Live rate loaded automatically (1 USD = {fetched_rate} GHS). You can still edit it above."
            )
        else:
            st.caption(f"🟡 Offline mode: using fallback rate (1 USD = {FALLBACK_RATE} GHS).")

        input_df = build_prediction_input_frame(
            company=company,
            weight_g=weight_g,
            ram_gb=ram_gb,
            front_camera=front_camera,
            back_camera=back_camera,
            battery_mah=battery_mah,
            screen_size=screen_size,
            launched_year=launched_year,
        )
        live_preview_usd = float(model.predict(input_df)[0])

        if st.button("Predict Launch Price", type="primary", width="stretch", key="home_predict_btn"):
            predicted_usd = float(model.predict(input_df)[0])
            predicted_ghs = predicted_usd * usd_to_ghs
            st.session_state["last_predicted_usd"] = predicted_usd

            st.success("Prediction Complete!")

            # Display USD and GHS side-by-side
            m1, m2 = st.columns(2)
            m1.metric(label="Estimated Price (USD)", value=f"${predicted_usd:,.2f}")
            m2.metric(label="Estimated Price (GHS)", value=f"GH₵ {predicted_ghs:,.2f}")

            st.caption(
                f"Typical error margin: ±$90 (±GH₵ {90 * usd_to_ghs:,.0f}) based on Random Forest test evaluation."
            )

    active_cfg = {
        "company": company,
        "weight_g": float(weight_g),
        "ram_gb": float(ram_gb),
        "front_camera": float(front_camera),
        "back_camera": float(back_camera),
        "battery_mah": float(battery_mah),
        "screen_size": float(screen_size),
        "launched_year": int(launched_year),
        "predicted_usd": live_preview_usd,
    }
    st.session_state["active_config"] = active_cfg

    with col_right:
        blueprint_svg = build_phone_blueprint_svg(
            company=company,
            screen_size=screen_size,
            weight_g=weight_g,
            ram_gb=ram_gb,
            back_camera_mp=back_camera,
            front_camera_mp=front_camera,
            battery_mah=battery_mah,
            launched_year=launched_year,
            price_usd=live_preview_usd,
        )
        render_svg_card(blueprint_svg, title="Live Architectural Blueprint")

        g_col1, g_col2 = st.columns([1.15, 0.85], gap="medium")
        with g_col1:
            render_svg_card(build_price_gauge_svg(live_preview_usd, usd_to_ghs), title="Price Tier Gauge")
        with g_col2, st.container(border=True):
            st.markdown("**Matched Device Class**")
            img_key = classify_device_image_key(
                live_preview_usd, back_camera, ram_gb, screen_size, screen_size >= 7.2
            )
            img_path = get_device_image_path(img_key)
            if img_path is not None:
                st.image(
                    str(img_path),
                    caption=f"Detected Class: {assign_price_tier(live_preview_usd)}",
                    width="stretch",
                )

    render_kpi_grid(
        [
            KpiCardSpec("Live Valuation (USD)", f"${live_preview_usd:,.2f}", f"Tier: {assign_price_tier(live_preview_usd)}", "blue"),
            KpiCardSpec("Ghana Market (GHS)", f"GH₵ {live_preview_usd * usd_to_ghs:,.2f}", f"@ {usd_to_ghs:.2f} GHS/USD", "green"),
            KpiCardSpec("Test Margin Band", "±$90.00", f"±GH₵ {90 * usd_to_ghs:,.0f}", "amber"),
            KpiCardSpec("Catalog Benchmark", f"{len(enriched_df)} Devices", f"Median ${enriched_df['Price_USD'].median():,.0f}", "slate"),
        ]
    )
    return usd_to_ghs, active_cfg


def render_hardware_visual_diagnostics(
    active_cfg: dict[str, Any],
    enriched_df: pd.DataFrame,
    usd_to_ghs: float,
) -> None:
    """Render live SVG optics, battery cutaway, ergonomics scale, and nearest real phones."""
    st.divider()
    st.html('<div id="sec-diagnostics" class="section-anchor"></div>')
    render_section_banner(
        "🧬",
        "Visual Hardware Telemetry & Nearest Real Smartphones",
        "Dynamic visual schematics reflecting your configured camera sensors, lithium cell endurance, physical footprint scale, and closest market matches.",
        badge="Visual Schematics",
    )

    back_mp = float(active_cfg.get("back_camera", 50.0))
    front_mp = float(active_cfg.get("front_camera", 16.0))
    batt_mah = float(active_cfg.get("battery_mah", 5000.0))
    weight_g = float(active_cfg.get("weight_g", 195.0))
    screen_in = float(active_cfg.get("screen_size", 6.5))
    lens_count = 1 if back_mp < 16 else (2 if back_mp < 48 else (3 if back_mp < 108 else 4))

    v1, v2, v3 = st.columns(3, gap="medium")
    with v1:
        render_svg_card(build_camera_array_svg(back_mp, front_mp, lens_count), title="Optical Array Topology")
    with v2:
        render_svg_card(build_battery_cutaway_svg(batt_mah, weight_g, screen_in), title="Battery Cell Cutaway")
    with v3:
        render_svg_card(build_ergonomics_scale_svg(screen_in, weight_g), title="Footprint & Ergonomics Scale")

    # Surface the closest real catalog phones matching the current slider specs
    work = enriched_df.copy()
    span_specs = [
        ("RAM_GB", float(active_cfg.get("ram_gb", 8.0)), 2.0),
        ("Back_Camera_MP", back_mp, 1.5),
        ("Battery_mAh", batt_mah, 1.2),
        ("Screen_Size_in", screen_in, 1.4),
        ("Price_USD", float(active_cfg.get("predicted_usd", 550.0)), 2.2),
    ]
    dist = pd.Series(0.0, index=work.index)
    for col, target_val, wt in span_specs:
        span = max(float(work[col].max() - work[col].min()), 1e-6)
        dist = dist + wt * (((work[col].astype(float) - target_val) / span) ** 2)
    work["Spec_Distance"] = dist
    nearest_df = work.sort_values("Spec_Distance").head(4)
    st.markdown("##### Closest Real Catalog Smartphones to Your Configuration")
    render_device_visual_cards(nearest_df, usd_to_ghs=usd_to_ghs, max_cards=4)


def render_model_and_artwork_showcase(
    model: Any,
    enriched_df: pd.DataFrame,
    active_cfg: dict[str, Any],
    usd_to_ghs: float,
) -> None:
    """Render Random Forest drivers, exploded architecture art, studio gallery, and catalog visual browser."""
    st.divider()
    st.html('<div id="sec-gallery" class="section-anchor"></div>')
    c_fi, c_arch = st.columns([1.2, 1.2], gap="large")
    with c_fi, st.container(border=True):
        st.subheader("📊 What Drives Smartphone Prices Most?")
        st.write(
            "Feature importance from your Random Forest model (higher percentage = stronger impact on launch price)."
        )
        grouped = extract_grouped_feature_importance(model)
        fi_df = pd.DataFrame(
            [{"Feature": k, "Importance (%)": round(v, 1)} for k, v in grouped.items()]
        ).sort_values("Importance (%)", ascending=True)

        bar = (
            alt.Chart(fi_df)
            .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2563EB")
            .encode(
                x=alt.X("Importance (%):Q", title="Impact on Price (%)"),
                y=alt.Y("Feature:N", sort=list(fi_df["Feature"]), title="Specification"),
                tooltip=["Feature", "Importance (%)"],
            )
            .properties(height=300)
        )
        st.altair_chart(bar, width="stretch")

    with c_arch, st.container(border=True):
        st.subheader("🛠️ Exploded Hardware Architecture")
        st.write(
            "Every prediction synthesizes display dimensions, memory tier, optical sensors, battery mass, and brand positioning."
        )
        exp_path = get_device_image_path("exploded")
        if exp_path is not None:
            st.image(
                str(exp_path),
                caption="OLED Panel • Vapor Cooling Frame • Lithium Cell • SoC/RAM • Multi-Lens Optics",
                width="stretch",
            )

    st.divider()
    render_section_banner(
        "🖼️",
        "Studio Device Archetype & Illustration Showcase",
        "Full responsive showcase of all 8 custom device illustrations paired with representative catalog models and pricing.",
        badge="8 Studio Visuals",
    )

    tier_counts = enriched_df["Image_Key"].value_counts().to_dict()
    artwork_cards: list[str] = []
    for key, title, desc in STUDIO_ARTWORK_SHOWCASE:
        uri = image_to_data_uri(key)
        count_val = tier_counts.get(key, len(enriched_df) if key in ("hero", "exploded") else 0)
        img_tag = (
            f'<img src="{uri}" alt="{html.escape(title)}" />'
            if uri
            else '<div style="height:165px;background:#EFF6FF;border-radius:12px;"></div>'
        )
        artwork_cards.append(
            f'<div class="device-card">'
            f"{img_tag}"
            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
            f'<span class="tier-badge">{html.escape(key.upper())}</span>'
            f'<span style="font-size:0.78rem;font-weight:700;color:#2563EB;">{count_val} models</span>'
            f"</div>"
            f'<div style="font-weight:700;font-size:1.0rem;color:#0F172A;">{html.escape(title)}</div>'
            f'<div style="font-size:0.84rem;color:#475569;line-height:1.45;">{html.escape(desc)}</div>'
            f"</div>"
        )
    st.html(f'<div class="device-card-grid">{"".join(artwork_cards)}</div>')

    st.divider()
    st.html('<div id="sec-catalog" class="section-anchor"></div>')
    st.subheader("📱 Visual Catalog Browser & Brand Price Comparison")
    f1, f2, f3 = st.columns([1.1, 1.1, 1.0])
    brands = ["All Brands"] + sorted(enriched_df["Brand_Canonical"].unique().tolist())
    tiers = ["All Tiers", "Budget", "Midrange", "Upper-Midrange", "Flagship", "Ultra-Flagship"]
    sel_brand = f1.selectbox("Filter by Brand", brands, key="gallery_brand_filter")
    sel_tier = f2.selectbox("Filter by Price Tier", tiers, key="gallery_tier_filter")
    sort_order = f3.selectbox(
        "Sort Order",
        ["Price: High to Low", "Price: Low to High", "Highest RAM", "Largest Battery"],
        key="gallery_sort_order",
    )

    view_df = enriched_df.copy()
    if sel_brand != "All Brands":
        view_df = view_df[view_df["Brand_Canonical"] == sel_brand]
    if sel_tier != "All Tiers":
        view_df = view_df[view_df["Price_Tier"] == sel_tier]

    sort_col, sort_asc = {
        "Price: High to Low": ("Price_USD", False),
        "Price: Low to High": ("Price_USD", True),
        "Highest RAM": ("RAM_GB", False),
        "Largest Battery": ("Battery_mAh", False),
    }[sort_order]
    view_df = view_df.sort_values(sort_col, ascending=sort_asc)

    if view_df.empty:
        st.info("No catalog smartphones match the selected brand and tier combination.")
    else:
        render_device_visual_cards(view_df, usd_to_ghs=usd_to_ghs, max_cards=8)

    # Interactive Brand Pricing Chart + Normalized Radar comparing user config against market median
    c_chart, c_radar = st.columns([1.3, 1.1], gap="large")
    with c_chart:
        brand_summary = (
            enriched_df.groupby("Brand_Canonical", as_index=False)
            .agg(Median_USD=("Price_USD", "median"), Models=("Model_Name", "count"))
            .sort_values("Median_USD", ascending=False)
        )
        brand_bar = (
            alt.Chart(brand_summary)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                x=alt.X("Median_USD:Q", title="Median Launch Price (USD)"),
                y=alt.Y("Brand_Canonical:N", sort="-x", title="Brand"),
                color=alt.value("#1D4ED8"),
                tooltip=["Brand_Canonical", "Median_USD", "Models"],
            )
            .properties(height=320, title="Median Smartphone Launch Price by Brand (USD)")
        )
        st.altair_chart(brand_bar, width="stretch")

    with c_radar:
        cfg_row = {
            "RAM_GB": float(active_cfg.get("ram_gb", 8.0)),
            "Back_Camera_MP": float(active_cfg.get("back_camera", 50.0)),
            "Front_Camera_MP": float(active_cfg.get("front_camera", 16.0)),
            "Battery_mAh": float(active_cfg.get("battery_mah", 5000.0)),
            "Screen_Size_in": float(active_cfg.get("screen_size", 6.5)),
            "Price_USD": float(active_cfg.get("predicted_usd", 550.0)),
        }
        market_median_row = {
            col: float(enriched_df[col].median())
            for col in ("RAM_GB", "Back_Camera_MP", "Front_Camera_MP", "Battery_mAh", "Screen_Size_in", "Price_USD")
        }
        flagship_row = enriched_df[enriched_df["Price_Tier"] == "Flagship"].iloc[0]
        radar_series = [
            {
                "name": f"Your {active_cfg.get('company', 'Config')}",
                "values": compute_normalized_radar_values(cfg_row, enriched_df),
            },
            {
                "name": "Market Median",
                "values": compute_normalized_radar_values(market_median_row, enriched_df),
            },
            {
                "name": str(flagship_row["Model_Name"])[:24],
                "values": compute_normalized_radar_values(flagship_row, enriched_df),
            },
        ]
        render_svg_card(
            build_radar_chart_svg(
                radar_series,
                ["RAM", "Rear Cam", "Selfie Cam", "Battery", "Screen", "Price"],
            ),
            title="Normalized Hardware DNA Radar",
            caption="Comparing active specs vs market median and benchmark flagship",
        )


def main() -> None:
    """Render the responsive Smartphone Price Predictor application."""
    model = load_model()
    df = load_data()
    enriched_df = load_enriched_data(df)
    fetched_rate, is_live = get_usd_to_ghs_rate()

    _initialize_session_state(df, model)

    effective_nav_fx = float(st.session_state.get("home_usd_to_ghs", fetched_rate))
    render_top_navbar(effective_nav_fx, is_live)
    render_hero_header(enriched_df, fetched_rate, is_live)

    usd_to_ghs, active_cfg = render_predictor_section(
        model, df, enriched_df, fetched_rate, is_live
    )
    render_sidebar_studio_panel(enriched_df, usd_to_ghs, is_live)
    render_hardware_visual_diagnostics(active_cfg, enriched_df, usd_to_ghs)
    render_model_and_artwork_showcase(model, enriched_df, active_cfg, usd_to_ghs)
    render_app_footer(
        total_models=len(enriched_df),
        total_brands=int(enriched_df["Brand_Canonical"].nunique()),
        usd_to_ghs=usd_to_ghs,
        is_live=is_live,
    )


if __name__ == "__main__":
    main()
