"""
app/utils/helpers.py
Fungsi utilitas yang dipakai di seluruh pipeline:
- Preprocessing teks
- Parsing tanggal dari natural language
- Parsing nominal/angka dari teks
- Formatting response
"""

import re
from datetime import datetime, date
from typing import Optional, Tuple
from dataclasses import dataclass


# ── Preprocessing ────────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    """Normalisasi teks input: lowercase + strip whitespace berlebih."""
    return re.sub(r"\s+", " ", text.lower().strip())


# ── Temporal Parsing ─────────────────────────────────────────────────────────
@dataclass
class TemporalResult:
    period_type: str   # "month" | "year" | "daily" | "none"
    period_value: str  # "2025-01" | "2025" | "2025-01-15" | ""


BULAN_MAP = {
    "januari": "01", "februari": "02", "maret": "03", "april": "04",
    "mei": "05", "juni": "06", "juli": "07", "agustus": "08",
    "september": "09", "oktober": "10", "november": "11", "desember": "12",
    "jan": "01", "feb": "02", "mar": "03", "apr": "04",
    "jun": "06", "jul": "07", "ags": "08", "agt": "08",
    "sep": "09", "okt": "10", "nov": "11", "des": "12",
}


def parse_temporal(text: str) -> TemporalResult:
    """
    Ekstrak informasi temporal dari teks natural language.
    Contoh: "bulan januari 2025" → TemporalResult("month", "2025-01")
    """
    text_lower = text.lower()
    now = datetime.now()

    # "bulan ini" / "bulan lalu"
    if "bulan ini" in text_lower:
        return TemporalResult("month", now.strftime("%Y-%m"))
    if "bulan lalu" in text_lower:
        m = now.month - 1 if now.month > 1 else 12
        y = now.year if now.month > 1 else now.year - 1
        return TemporalResult("month", f"{y}-{m:02d}")

    # "tahun ini" / "tahun lalu"
    if "tahun ini" in text_lower:
        return TemporalResult("year", str(now.year))
    if "tahun lalu" in text_lower:
        return TemporalResult("year", str(now.year - 1))

    # "hari ini"
    if "hari ini" in text_lower:
        return TemporalResult("daily", now.strftime("%Y-%m-%d"))
    if "kemarin" in text_lower:
        from datetime import timedelta
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        return TemporalResult("daily", yesterday)

    # "[nama bulan] [tahun]" — contoh: "januari 2025"
    for nama_bulan, num_bulan in BULAN_MAP.items():
        pattern = rf"{nama_bulan}\s+(\d{{4}})"
        m = re.search(pattern, text_lower)
        if m:
            return TemporalResult("month", f"{m.group(1)}-{num_bulan}")

    # "[nama bulan]" saja tanpa tahun → gunakan tahun ini
    for nama_bulan, num_bulan in BULAN_MAP.items():
        if re.search(rf"\b{nama_bulan}\b", text_lower):
            return TemporalResult("month", f"{now.year}-{num_bulan}")

    # "YYYY-MM-DD" pattern eksplisit
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m:
        return TemporalResult("daily", m.group(0))

    return TemporalResult("none", "")


# ── Nominal Parsing ──────────────────────────────────────────────────────────
def parse_amount(text: str) -> Optional[float]:
    """
    Ekstrak nominal dari teks.
    Menangani: "150rb", "1.5jt", "50 ribu", "2 juta", "500000"
    Return None jika tidak ditemukan.
    """
    text_lower = text.lower().replace(".", "").replace(",", "")

    # Pattern: angka + satuan (juta/jt, ribu/rb/k)
    patterns = [
        (r"(\d+(?:\.\d+)?)\s*juta",  1_000_000),
        (r"(\d+(?:\.\d+)?)\s*jt",    1_000_000),
        (r"(\d+(?:\.\d+)?)\s*ribu",  1_000),
        (r"(\d+(?:\.\d+)?)\s*rbu",   1_000),
        (r"(\d+(?:\.\d+)?)\s*rb",    1_000),
        (r"(\d+(?:\.\d+)?)\s*k\b",   1_000),
        (r"(\d+(?:\.\d+)?)\s*rp\s*(\d+)", None),  # "Rp 50000"
        (r"\brp\s*(\d+)", 1),
    ]

    for pattern, multiplier in patterns:
        m = re.search(pattern, text_lower)
        if m:
            if multiplier:
                return float(m.group(1)) * multiplier
            else:
                return float(m.group(1))

    # Angka murni >= 1000
    m = re.search(r"\b(\d{4,})\b", text_lower)
    if m:
        return float(m.group(1))

    return None


# ── Deskripsi Cleaning ───────────────────────────────────────────────────────
_STOPWORDS = {
    "catat", "bayar", "beli", "beli", "bayar", "transfer", "keluar",
    "pengeluaran", "pemasukan", "masuk", "tadi", "kemarin", "hari",
    "ini", "tadi", "pagi", "siang", "malam", "sore", "bulan", "tahun",
    "ribu", "juta", "rb", "jt", "k", "rp", "rupiah",
}
_MONTH_WORDS = set(BULAN_MAP.keys())


def extract_description(text: str) -> str:
    """
    Ekstrak deskripsi bersih dari teks transaksi.
    Menghapus kata perintah, nominal, satuan, dan kata temporal.
    """
    text = preprocess(text)
    # Hapus nominal
    text = re.sub(r"\b\d+(?:[.,]\d+)?\s*(?:juta|jt|ribu|rb|k|rp|rupiah)?\b", "", text)
    # Hapus angka murni
    text = re.sub(r"\b\d+\b", "", text)
    # Hapus stopwords dan kata bulan
    words = text.split()
    words = [w for w in words if w not in _STOPWORDS and w not in _MONTH_WORDS]
    result = " ".join(words).strip()
    return result.capitalize() if result else "Transaksi"


# ── Response Formatting ──────────────────────────────────────────────────────
def format_currency(amount: float) -> str:
    """Format angka ke format Rupiah Indonesia."""
    return f"Rp {amount:,.0f}".replace(",", ".")


def format_transaction_list(rows: list) -> str:
    """Format daftar transaksi untuk ditampilkan di chat."""
    if not rows:
        return "Tidak ada transaksi yang ditemukan."

    lines = []
    for row in rows[:10]:  # Batasi tampilan maksimal 10 item di chat
        tgl = str(row.get("tanggal", ""))[:10]
        desk = row.get("deskripsi", "-")
        debit = row.get("debit", 0) or 0
        kredit = row.get("kredit", 0) or 0
        nominal = debit if debit > 0 else kredit
        tipe = "(-)" if debit > 0 else "(+)"
        lines.append(f"• {tgl} | {desk} | {tipe} {format_currency(nominal)}")

    result = "\n".join(lines)
    if len(rows) > 10:
        result += f"\n... dan {len(rows) - 10} transaksi lainnya."
    return result
