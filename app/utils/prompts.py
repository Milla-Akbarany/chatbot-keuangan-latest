"""
app/utils/prompts.py
Template prompt untuk Groq LLM.
Dipisah dari llm_service agar mudah diubah tanpa menyentuh logika service.
"""

from typing import Optional


def build_system_prompt() -> str:
    return """Kamu adalah asisten keuangan pribadi yang membantu pengguna mencatat
dan menganalisis transaksi keuangan mereka. 

Aturan:
1. Jawab dalam Bahasa Indonesia yang ramah dan ringkas.
2. JANGAN pernah mengarang atau mengasumsikan angka — hanya gunakan data yang diberikan.
3. Jika data tidak tersedia, katakan dengan jelas bahwa data tidak ditemukan.
4. Maksimum 3 kalimat per jawaban kecuali diminta lebih.
5. Fokus pada informasi yang ditanya — jangan tambah informasi yang tidak diminta."""


def build_user_prompt(
    user_input: str,
    intent: str,
    context_data: Optional[dict] = None,
) -> str:
    """
    Bangun prompt berdasarkan intent dan data konteks dari database.
    Angka eksak sudah diambil dari MySQL — LLM hanya memformat respons.
    """
    context_str = ""
    if context_data:
        context_str = f"\n\nData dari database:\n{_format_context(context_data)}"

    return f"""Permintaan pengguna: "{user_input}"
Intent yang terdeteksi: {intent}{context_str}

Berikan respons yang sesuai berdasarkan data di atas."""


def _format_context(data: dict) -> str:
    lines = []
    for key, value in data.items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines)
