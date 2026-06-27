"""
streamlit_ui/app.py
UI chatbot berbasis Streamlit.
Hanya memanggil FastAPI backend — tidak ada logika chatbot di sini.

Jalankan: streamlit run streamlit_ui/app.py
"""

import streamlit as st
import requests
import uuid
from datetime import datetime

# ── Konfigurasi ───────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="Chatbot Keuangan",
    page_icon="💰",
    layout="wide",
)


# ── Helper API calls ─────────────────────────────────────────────────────────
def api_post(endpoint: str, data: dict, token: str = None) -> dict:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        r = requests.post(f"{API_BASE}{endpoint}", json=data, headers=headers, timeout=30)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


def api_get(endpoint: str, params: dict = None, token: str = None) -> dict:
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        r = requests.get(f"{API_BASE}{endpoint}", params=params, headers=headers, timeout=10)
        return r.json()
    except Exception as e:
        return {"error": str(e)}


# ── Session State Init ───────────────────────────────────────────────────────
if "token" not in st.session_state:
    st.session_state.token = None
if "username" not in st.session_state:
    st.session_state.username = None
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_confirm" not in st.session_state:
    st.session_state.pending_confirm = False


# ── Login / Register ─────────────────────────────────────────────────────────
def show_login():
    st.title("💰 Chatbot Keuangan")
    tab_login, tab_register = st.tabs(["Login", "Daftar"])

    with tab_login:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Masuk", type="primary"):
            resp = requests.post(
                f"{API_BASE}/auth/login",
                data={"username": username, "password": password},
                timeout=10,
            ).json()
            if "access_token" in resp:
                st.session_state.token = resp["access_token"]
                st.session_state.username = username
                st.rerun()
            else:
                st.error(resp.get("detail", "Login gagal."))

    with tab_register:
        new_user = st.text_input("Username baru", key="reg_user")
        new_pass = st.text_input("Password", type="password", key="reg_pass")
        full_name = st.text_input("Nama lengkap (opsional)", key="reg_name")
        if st.button("Daftar", type="primary"):
            resp = api_post("/auth/register", {
                "username": new_user,
                "password": new_pass,
                "full_name": full_name,
            })
            if "user_id" in resp:
                st.success("Registrasi berhasil! Silakan login.")
            else:
                st.error(resp.get("detail", "Registrasi gagal."))


# ── Chat UI ──────────────────────────────────────────────────────────────────
def show_chat():
    st.title(f"💰 Chatbot Keuangan — {st.session_state.username}")

    col_chat, col_dashboard = st.columns([2, 1])

    with col_chat:
        # Tampilkan riwayat pesan
        chat_container = st.container(height=450)
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
                    if msg.get("latency"):
                        st.caption(f"⏱ {msg['latency']}ms")

        # Input pesan
        if st.session_state.pending_confirm:
            col_ya, col_batal = st.columns(2)
            with col_ya:
                if st.button("✅ Ya, simpan", type="primary", use_container_width=True):
                    _send_confirmation(True)
            with col_batal:
                if st.button("❌ Batal", use_container_width=True):
                    _send_confirmation(False)
        else:
            prompt = st.chat_input("Ketik pesan Anda...")
            if prompt:
                _send_message(prompt)

        # Tombol reset sesi
        if st.button("🔄 Mulai percakapan baru"):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.pending_confirm = False
            st.rerun()

    with col_dashboard:
        show_summary_sidebar()

    # Sidebar logout
    with st.sidebar:
        st.write(f"👤 **{st.session_state.username}**")
        if st.button("Keluar"):
            st.session_state.token = None
            st.session_state.username = None
            st.session_state.messages = []
            st.rerun()


def _send_message(text: str):
    st.session_state.messages.append({"role": "user", "content": text})
    resp = api_post(
        "/chat/message",
        {"session_id": st.session_state.session_id, "message": text},
        token=st.session_state.token,
    )
    bot_msg = resp.get("response", "Terjadi kesalahan.")
    st.session_state.messages.append({
        "role": "assistant",
        "content": bot_msg,
        "latency": resp.get("latency_ms"),
    })
    if resp.get("needs_confirmation"):
        st.session_state.pending_confirm = True
    st.rerun()


def _send_confirmation(confirm: bool):
    st.session_state.pending_confirm = False
    resp = api_post(
        "/chat/confirm",
        {"session_id": st.session_state.session_id, "confirm": confirm},
        token=st.session_state.token,
    )
    st.session_state.messages.append({
        "role": "assistant",
        "content": resp.get("response", ""),
    })
    st.rerun()


# ── Dashboard Sidebar ─────────────────────────────────────────────────────────
def show_summary_sidebar():
    st.subheader("📊 Ringkasan Bulan Ini")
    now = datetime.now()
    period = now.strftime("%Y-%m")
    data = api_get(
        "/transactions/summary",
        params={"period_type": "month", "period_value": period},
        token=st.session_state.token,
    )
    if "formatted" in data:
        f = data["formatted"]
        st.metric("Pemasukan", f.get("total_debit", "-"))
        st.metric("Pengeluaran", f.get("total_kredit", "-"))
        saldo = data.get("saldo_bersih", 0)
        st.metric("Saldo Bersih", f.get("saldo_bersih", "-"),
                  delta_color="normal" if saldo >= 0 else "inverse")
    else:
        st.info("Data belum tersedia.")

    st.divider()
    st.subheader("📋 Transaksi Terakhir")
    txn_data = api_get(
        "/transactions/list",
        params={"period_type": "month", "period_value": period, "limit": 5},
        token=st.session_state.token,
    )
    items = txn_data.get("items", [])
    if items:
        for item in items:
            debit = item.get("debit", 0) or 0
            kredit = item.get("kredit", 0) or 0
            nominal = debit if debit > 0 else kredit
            tipe = "⬆️" if debit > 0 else "⬇️"
            st.write(f"{tipe} **{item.get('sub_kategori', '-')}** — Rp {nominal:,.0f}")
            st.caption(str(item.get("tanggal", ""))[:10])
    else:
        st.info("Belum ada transaksi.")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    if not st.session_state.token:
        show_login()
    else:
        show_chat()


if __name__ == "__main__":
    main()
