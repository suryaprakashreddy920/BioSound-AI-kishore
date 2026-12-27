from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import APP_NAME, APP_SUBTITLE, ASSET_DIR


def apply_theme() -> None:
    stylesheet = ASSET_DIR / "style.css"
    if stylesheet.is_file():
        css = stylesheet.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand() -> None:
    st.sidebar.markdown(
        f"""
        <div class="brand-lockup">
            <div class="brand-mark">✳</div>
            <div><strong>{APP_NAME}</strong><small>FIELD SOUND INTELLIGENCE</small></div>
        </div>
        <div class="sidebar-caption">{APP_SUBTITLE}</div>
        """,
        unsafe_allow_html=True,
    )


def mode_badge(mode: str) -> str:
    if mode == "trained-model":
        return "TRAINED MODEL"
    return "DEMONSTRATION"


def safe_error_message(error: Exception) -> str:
    return str(error) if str(error).strip() else "The requested operation could not be completed."
