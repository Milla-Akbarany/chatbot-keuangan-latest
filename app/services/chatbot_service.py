"""
app/services/chatbot_service.py
Orchestrator utama pipeline chatbot.

Alur per request:
  preprocess → embed → classify_intent → resolve_entity → parse_temporal
  → route → execute (SQL / template) → log → return response

Perbaikan dari prototype lama:
  1. TIDAK ADA bypass intent classifier
  2. SATU panggilan Qdrant untuk entity resolution
  3. Logging wajib setiap request
  4. UUID untuk semua ID Qdrant
  5. Credentials dari .env
  6. Semua SQL parameterized
"""

import time
from datetime import datetime, date
from typing import Optional
from dataclasses import dataclass, field

from app.services import embedding_service, qdrant_service, mysql_service, llm_service
from app.utils.helpers import (
    preprocess, parse_temporal, parse_amount,
    extract_description, format_currency, format_transaction_list,
)
from app.config.settings import get_settings

settings = get_settings()


@dataclass
class ChatResult:
    log_id: int
    intent: str
    confidence: float
    response: str
    needs_confirmation: bool = False
    pending_data: Optional[dict] = None
    latency_ms: int = 0


# ── Session state (in-memory, untuk pending konfirmasi) ──────────────────────
# Untuk production: ganti dengan Redis
_pending_confirmations: dict[str, dict] = {}


def process_message(
    user_input: str,
    session_id: str,
    user_id: int,
) -> ChatResult:
    """
    Entry point utama untuk setiap pesan user.
    Semua step diukur latency-nya dan dilog ke query_log.
    """
    t_start = time.time()
    request_ts = datetime.utcnow()
    log_data: dict = {
        "user_id": user_id,
        "session_id": session_id,
        "request_ts": request_ts,
        "user_input": user_input,
        "intent_threshold_used": settings.threshold_intent,
        "model_version": settings.embedding_model,
        "threshold_version": f"intent={settings.threshold_intent},entity={settings.threshold_entity}",
    }

    try:
        # ── Step 1: Preprocess ───────────────────────────────────────────────
        clean_text = preprocess(user_input)
        log_data["preprocessed_input"] = clean_text

        # ── Step 2: Embed ────────────────────────────────────────────────────
        vector, embed_ms = embedding_service.embed(clean_text)
        log_data["latency_embed_ms"] = embed_ms

        # ── Step 3: Intent Classification (TIDAK ADA bypass) ─────────────────
        t_qdrant = time.time()
        intent_result = qdrant_service.classify_intent(vector)
        intent = intent_result.intent_name
        log_data["predicted_intent"] = intent
        log_data["intent_confidence"] = intent_result.confidence
        log_data["intent_detected_via"] = intent_result.detected_via

        # ── Step 4: Entity Resolution (SATU panggilan Qdrant) ─────────────────
        entity_result = qdrant_service.resolve_entity(vector, clean_text)
        log_data["detected_jenis_akun"] = entity_result.jenis_akun
        log_data["detected_sub_kategori"] = entity_result.sub_kategori
        log_data["entity_confidence"] = entity_result.confidence
        log_data["entity_detected_via"] = entity_result.detected_via
        log_data["latency_qdrant_ms"] = int((time.time() - t_qdrant) * 1000)

        # ── Step 5: Temporal Parsing ──────────────────────────────────────────
        temporal = parse_temporal(clean_text)
        log_data["period_type"] = temporal.period_type
        log_data["period_value"] = temporal.period_value

        # ── Step 6: Route ke handler yang sesuai ─────────────────────────────
        t_sql = time.time()
        result = _route(
            intent=intent,
            clean_text=clean_text,
            vector=vector,
            entity=entity_result,
            temporal=temporal,
            session_id=session_id,
            user_id=user_id,
        )
        log_data["latency_sql_ms"] = int((time.time() - t_sql) * 1000)

        # Update log dengan hasil
        log_data.update({
            "generated_sql": result.get("sql"),
            "sql_success": result.get("sql_success", True),
            "sql_rows_affected": result.get("rows_affected", 0),
            "response_text": result.get("response"),
            "response_type": result.get("response_type", "success"),
        })

    except Exception as e:
        log_data.update({
            "response_text": "Terjadi kesalahan pada sistem. Silakan coba lagi.",
            "response_type": "system_error",
            "sql_success": False,
        })
        result = {
            "response": log_data["response_text"],
            "needs_confirmation": False,
            "pending_data": None,
            "response_type": "system_error",
        }

    # ── Step 7: Logging (wajib, setiap request) ────────────────────────────
    total_ms = int((time.time() - t_start) * 1000)
    log_data["latency_total_ms"] = total_ms
    log_id = mysql_service.write_query_log(log_data)

    return ChatResult(
        log_id=log_id,
        intent=log_data.get("predicted_intent", "unknown"),
        confidence=log_data.get("intent_confidence", 0.0),
        response=result.get("response", ""),
        needs_confirmation=result.get("needs_confirmation", False),
        pending_data=result.get("pending_data"),
        latency_ms=total_ms,
    )


# ── Konfirmasi transaksi ──────────────────────────────────────────────────────
def process_confirmation(session_id: str, user_id: int, confirm: bool) -> ChatResult:
    """
    Proses konfirmasi user untuk transaksi yang pending.
    Dipanggil setelah user menjawab "ya" atau "tidak".
    """
    pending = _pending_confirmations.pop(session_id, None)
    if not pending:
        return ChatResult(
            log_id=0,
            intent="confirm",
            confidence=1.0,
            response="Tidak ada transaksi yang menunggu konfirmasi.",
            latency_ms=0,
        )

    if not confirm:
        return ChatResult(
            log_id=0,
            intent="confirm",
            confidence=1.0,
            response="Baik, transaksi dibatalkan.",
            latency_ms=0,
        )

    t0 = time.time()
    txn_id = mysql_service.insert_transaction(user_id, pending)

    # Upsert ke Qdrant setelah berhasil tersimpan ke MySQL
    vector, _ = embedding_service.embed(pending.get("deskripsi", ""))
    nominal = pending.get("debit", 0) or pending.get("kredit", 0)
    tipe = "debit" if pending.get("debit", 0) > 0 else "kredit"
    qdrant_service.upsert_transaction(
        vector=vector,
        transaction_id=txn_id,
        user_id=user_id,
        tanggal=str(pending.get("tanggal")),
        deskripsi=pending.get("deskripsi", ""),
        jenis_akun=pending.get("jenis_akun", ""),
        sub_kategori=pending.get("sub_kategori", ""),
        nominal=nominal,
        tipe=tipe,
    )

    latency = int((time.time() - t0) * 1000)
    response = (
        f"✅ Transaksi berhasil dicatat!\n"
        f"📝 {pending.get('deskripsi')}\n"
        f"💰 {format_currency(nominal)}\n"
        f"🏷️ {pending.get('jenis_akun')} → {pending.get('sub_kategori')}\n"
        f"📅 {pending.get('tanggal')}"
    )

    return ChatResult(
        log_id=0,
        intent="confirm",
        confidence=1.0,
        response=response,
        latency_ms=latency,
    )


# ── Router ─────────────────────────────────────────────────────────────────────
def _route(intent, clean_text, vector, entity, temporal, session_id, user_id) -> dict:
    handlers = {
        "catat_transaksi":      _handle_catat,
        "tanya_saldo":          _handle_saldo,
        "tanya_total_akun":     _handle_total,
        "tanya_total_kategori": _handle_total,
        "lihat_rincian":        _handle_rincian,
        "greeting":             _handle_greeting,
        "help":                 _handle_help,
        "unknown":              _handle_unknown,
    }
    handler = handlers.get(intent, _handle_unknown)
    return handler(
        clean_text=clean_text,
        entity=entity,
        temporal=temporal,
        session_id=session_id,
        user_id=user_id,
    )


# ── Handlers ──────────────────────────────────────────────────────────────────
def _handle_catat(clean_text, entity, temporal, session_id, user_id) -> dict:
    nominal = parse_amount(clean_text)
    if not nominal:
        return {
            "response": "Maaf, saya tidak dapat mendeteksi nominal transaksi. "
                        "Contoh: 'catat beli makan siang 35 ribu'",
            "response_type": "validation_error",
            "sql_success": False,
        }

    deskripsi = extract_description(clean_text)
    tanggal = date.today().isoformat() if temporal.period_type == "none" else temporal.period_value

    # Tentukan debit/kredit berdasarkan jenis akun
    jenis = entity.jenis_akun.lower()
    if "pendapatan" in jenis or "aset" in jenis:
        debit, kredit = nominal, 0
    else:
        debit, kredit = 0, nominal

    pending_data = {
        "tanggal":     tanggal,
        "deskripsi":   deskripsi,
        "debit":       debit,
        "kredit":      kredit,
        "jenis_akun":  entity.jenis_akun,
        "sub_kategori": entity.sub_kategori,
    }
    _pending_confirmations[session_id] = pending_data

    tipe_str = "pemasukan" if debit > 0 else "pengeluaran"
    response = (
        f"Konfirmasi pencatatan {tipe_str}:\n"
        f"📝 Deskripsi  : {deskripsi}\n"
        f"💰 Nominal    : {format_currency(nominal)}\n"
        f"🏷️ Kategori   : {entity.jenis_akun} → {entity.sub_kategori}\n"
        f"📅 Tanggal    : {tanggal}\n\n"
        f"Pilih 'ya' untuk menyimpan atau 'batal' untuk membatalkan."
    )
    return {
        "response": response,
        "needs_confirmation": True,
        "pending_data": pending_data,
        "response_type": "success",
        "sql_success": True,
        "rows_affected": 0,
    }


def _handle_saldo(clean_text, entity, temporal, session_id, user_id) -> dict:
    total_debit, sql_d = mysql_service.get_total(
        user_id, "debit", temporal.period_type, temporal.period_value)
    total_kredit, sql_k = mysql_service.get_total(
        user_id, "kredit", temporal.period_type, temporal.period_value)
    saldo = total_debit - total_kredit

    period_str = f" ({temporal.period_value})" if temporal.period_value else ""
    response = (
        f"💰 Saldo Keuangan{period_str}\n"
        f"Total Pemasukan : {format_currency(total_debit)}\n"
        f"Total Pengeluaran: {format_currency(total_kredit)}\n"
        f"Saldo Bersih    : {format_currency(saldo)}"
    )
    return {
        "response": response,
        "sql": f"{sql_d} | {sql_k}",
        "sql_success": True,
        "rows_affected": 1,
        "response_type": "success",
    }


def _handle_total(clean_text, entity, temporal, session_id, user_id) -> dict:
    # Tentukan kolom berdasarkan jenis akun
    if entity.jenis_akun and "pendapatan" in entity.jenis_akun.lower():
        kolom = "debit"
    else:
        kolom = "kredit"

    total, sql = mysql_service.get_total(
        user_id, kolom,
        temporal.period_type, temporal.period_value,
        entity.jenis_akun or None,
        entity.sub_kategori or None,
    )

    period_str = f" {temporal.period_value}" if temporal.period_value else ""
    sub_str = f" ({entity.sub_kategori})" if entity.sub_kategori else ""
    response = f"Total{sub_str}{period_str}: {format_currency(total)}"

    return {
        "response": response,
        "sql": sql,
        "sql_success": True,
        "rows_affected": 1,
        "response_type": "success",
    }


def _handle_rincian(clean_text, entity, temporal, session_id, user_id) -> dict:
    rows, sql = mysql_service.get_transactions(
        user_id,
        temporal.period_type, temporal.period_value,
        entity.jenis_akun or None,
        entity.sub_kategori or None,
    )
    response = format_transaction_list(rows)
    period_str = f" {temporal.period_value}" if temporal.period_value else ""
    header = f"📋 Rincian Transaksi{period_str}:\n"

    return {
        "response": header + response,
        "sql": sql,
        "sql_success": True,
        "rows_affected": len(rows),
        "response_type": "success",
    }


def _handle_greeting(*args, **kwargs) -> dict:
    return {
        "response": (
            "Halo! Saya asisten keuangan Anda 👋\n"
            "Saya bisa membantu Anda:\n"
            "• Mencatat transaksi (ketik 'catat ...')\n"
            "• Cek saldo (ketik 'cek saldo')\n"
            "• Lihat rincian transaksi\n"
            "• Hitung total pengeluaran/pemasukan\n\n"
            "Apa yang bisa saya bantu?"
        ),
        "response_type": "success",
        "sql_success": True,
        "rows_affected": 0,
    }


def _handle_help(*args, **kwargs) -> dict:
    return {
        "response": (
            "📖 Panduan Penggunaan:\n\n"
            "🔹 Catat pengeluaran: 'catat beli makan 35 ribu'\n"
            "🔹 Catat pemasukan : 'catat gajian 5 juta'\n"
            "🔹 Cek saldo       : 'cek saldo bulan ini'\n"
            "🔹 Total kategori  : 'total makan bulan januari'\n"
            "🔹 Lihat rincian   : 'lihat transaksi bulan ini'\n"
        ),
        "response_type": "success",
        "sql_success": True,
        "rows_affected": 0,
    }


def _handle_unknown(*args, **kwargs) -> dict:
    return {
        "response": (
            "Maaf, saya kurang memahami permintaan Anda. "
            "Ketik 'bantuan' untuk melihat contoh perintah yang tersedia."
        ),
        "response_type": "low_confidence",
        "sql_success": True,
        "rows_affected": 0,
    }
