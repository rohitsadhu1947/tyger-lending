"""FastAPI routes for chat, streaming, products, TTS, WhatsApp, and health."""

from __future__ import annotations

import base64
import json
import logging
import uuid

import httpx
from fastapi import APIRouter, Form, Request
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from app.api.schemas import ChatRequest, ChatResponse, SourceReference
from app.rag.chain import chat, chat_stream, cache
from app.config import (
    CHROMADB_PATH, COLLECTION_NAME, SARVAM_API_KEY,
    TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN,
)

log = logging.getLogger(__name__)

router = APIRouter()

# In-memory conversation store (web)
conversations: dict[str, list[dict]] = {}

# WhatsApp conversation store — keyed by phone number
wa_conversations: dict[str, list[dict]] = {}


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Non-streaming chat endpoint."""
    conv_id = request.conversation_id or str(uuid.uuid4())
    history = conversations.get(conv_id, [])

    # Add history from request if provided
    if request.history:
        history = [{"role": m.role, "content": m.content} for m in request.history]

    result = chat(request.message, history)

    # Update conversation history
    history.append({"role": "user", "content": request.message})
    history.append({"role": "assistant", "content": result["response"]})
    conversations[conv_id] = history

    sources = [
        SourceReference(
            product=s["product"],
            section=s["section"],
            page=s["page"],
            company=s.get("company", ""),
        )
        for s in result["sources"]
    ]

    return ChatResponse(
        response=result["response"],
        sources=sources,
        conversation_id=conv_id,
    )


@router.get("/chat/stream")
async def chat_stream_endpoint(message: str, conversation_id: str = ""):
    """SSE streaming chat endpoint."""
    conv_id = conversation_id or str(uuid.uuid4())
    history = conversations.get(conv_id, [])

    async def event_generator():
        # Send conversation ID first
        yield f"event: init\ndata: {json.dumps({'conversation_id': conv_id})}\n\n"

        full_response = ""
        for event in chat_stream(message, history):
            if event["type"] == "token":
                full_response += event["data"]
                yield f"event: token\ndata: {json.dumps({'text': event['data']})}\n\n"
            elif event["type"] == "guardrail":
                full_response = event["data"]
                yield f"event: token\ndata: {json.dumps({'text': event['data']})}\n\n"
            elif event["type"] == "override":
                full_response = event["data"]
                yield f"event: override\ndata: {json.dumps({'text': event['data']})}\n\n"
            elif event["type"] == "followups":
                yield f"event: followups\ndata: {json.dumps({'followups': event['data']})}\n\n"
            elif event["type"] == "sources":
                yield f"event: sources\ndata: {json.dumps({'sources': event['data']})}\n\n"
            elif event["type"] == "error":
                yield f"event: error\ndata: {json.dumps({'message': event['data']})}\n\n"
            elif event["type"] == "done":
                # Update conversation history
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": full_response})
                conversations[conv_id] = history
                yield f"event: done\ndata: {json.dumps({})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/tts")
async def text_to_speech(request: Request):
    """Convert text to speech using Sarvam AI Bulbul v3."""
    body = await request.json()
    text = body.get("text", "")

    if not text:
        return Response(status_code=400, content="No text provided")

    # Sarvam has a 2500 char limit for v3; truncate if needed
    if len(text) > 2400:
        text = text[:2400]

    payload = {
        "text": text,
        "target_language_code": "en-IN",
        "model": "bulbul:v3",
        "speaker": "simran",
        "pace": 1.0,
        "speech_sample_rate": 24000,
        "output_audio_codec": "mp3",
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            "https://api.sarvam.ai/text-to-speech",
            json=payload,
            headers={
                "api-subscription-key": SARVAM_API_KEY,
                "Content-Type": "application/json",
            },
        )

    if resp.status_code != 200:
        return Response(status_code=resp.status_code, content=resp.text)

    data = resp.json()
    audio_b64 = data["audios"][0]
    audio_bytes = base64.b64decode(audio_b64)

    return Response(content=audio_bytes, media_type="audio/mpeg")


@router.get("/products")
async def get_products():
    """Return the product registry."""
    import json as json_mod
    from pathlib import Path

    registry_path = Path(__file__).resolve().parent.parent.parent / "data" / "product_registry.json"
    with open(registry_path) as f:
        return json_mod.load(f)


@router.post("/cache/clear")
async def clear_cache():
    """Clear the response cache. Call after re-ingestion or product updates."""
    cache.invalidate_all()
    return {"status": "ok", "message": "Response cache cleared"}


@router.get("/cache/stats")
async def cache_stats():
    """Return response cache statistics."""
    return cache.stats()


@router.get("/health")
async def health_check():
    """Check backend and ChromaDB status."""
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMADB_PATH)
        collection = client.get_collection(name=COLLECTION_NAME)
        chunk_count = collection.count()
        db_status = "connected"
    except Exception as e:
        chunk_count = 0
        db_status = f"error: {str(e)}"

    cache_info = cache.stats()

    return {
        "status": "running",
        "chromadb": db_status,
        "chunk_count": chunk_count,
        "cache": cache_info,
    }


# ---------------------------------------------------------------------------
# WhatsApp via Twilio
# ---------------------------------------------------------------------------

_WA_MAX_LEN = 1500  # Twilio WhatsApp limit is 1600; leave room for formatting


async def _transcribe_voice_note(media_url: str, content_type: str) -> str:
    """Download a WhatsApp voice note from Twilio and transcribe via Sarvam STT.

    Returns the transcribed text, or empty string on failure.
    """
    # Determine file extension from content type
    ext_map = {
        "audio/ogg": "ogg",
        "audio/mpeg": "mp3",
        "audio/mp4": "m4a",
        "audio/amr": "amr",
        "audio/wav": "wav",
        "audio/x-wav": "wav",
    }
    ext = ext_map.get(content_type, "ogg")  # WhatsApp voice notes are usually ogg/opus

    try:
        # Download audio from Twilio (requires basic auth)
        auth = (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN) if TWILIO_ACCOUNT_SID else None
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            resp = await client.get(media_url, auth=auth)
            if resp.status_code != 200:
                log.error("Failed to download voice note: HTTP %s", resp.status_code)
                return ""
            audio_bytes = resp.content

        log.info("Downloaded voice note: %d bytes, type=%s", len(audio_bytes), content_type)

        # Send to Sarvam STT
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.sarvam.ai/speech-to-text",
                headers={"api-subscription-key": SARVAM_API_KEY},
                files={"file": (f"voice.{ext}", audio_bytes, content_type)},
                data={
                    "model": "saarika:v2.5",
                    "language_code": "unknown",  # Auto-detect Hindi/English
                },
            )

        if resp.status_code != 200:
            log.error("Sarvam STT error: HTTP %s — %s", resp.status_code, resp.text[:200])
            return ""

        data = resp.json()
        transcript = data.get("transcript", "").strip()
        detected_lang = data.get("language_code", "unknown")
        log.info("STT transcript (%s): %s", detected_lang, transcript[:100])
        return transcript

    except Exception as e:
        log.error("Voice transcription failed: %s", str(e), exc_info=True)
        return ""


def _strip_markdown(text: str) -> str:
    """Convert markdown to plain text for WhatsApp (basic)."""
    import re
    # Bold: **text** or __text__ → *text* (WhatsApp bold)
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    text = re.sub(r"__(.+?)__", r"*\1*", text)
    # Headers: ### Title → *Title*
    text = re.sub(r"^#{1,4}\s+(.+)$", r"*\1*", text, flags=re.MULTILINE)
    # Remove markdown table pipes — keep content readable
    # |Col1|Col2| → Col1 | Col2
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            # Table row — clean up
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            if all(set(c) <= set("- :") for c in cells):
                continue  # Skip separator rows like |---|---|
            lines.append(" | ".join(cells))
        else:
            lines.append(line)
    return "\n".join(lines)


def _split_message(text: str, max_len: int = _WA_MAX_LEN) -> list[str]:
    """Split a long message into WhatsApp-sized chunks at paragraph boundaries."""
    if len(text) <= max_len:
        return [text]

    parts = []
    current = ""
    for para in text.split("\n\n"):
        if len(current) + len(para) + 2 > max_len:
            if current:
                parts.append(current.strip())
            # If single paragraph exceeds limit, hard-split at max_len
            while len(para) > max_len:
                parts.append(para[:max_len])
                para = para[max_len:]
            current = para
        else:
            current += ("\n\n" if current else "") + para
    if current.strip():
        parts.append(current.strip())
    return parts if parts else [text[:max_len]]


@router.post("/whatsapp")
async def whatsapp_webhook(
    Body: str = Form(""),
    From: str = Form(""),
    To: str = Form(""),
    NumMedia: str = Form("0"),
    MediaUrl0: str = Form(""),
    MediaContentType0: str = Form(""),
):
    """Twilio WhatsApp incoming message webhook.

    Twilio POSTs form data with Body, From, To, etc.
    Supports text messages AND voice notes (auto-transcribed via Sarvam STT).
    """
    from twilio.twiml.messaging_response import MessagingResponse

    user_msg = Body.strip()
    sender = From  # e.g. whatsapp:+919876543210
    is_voice = False

    # Handle voice notes — Twilio sends audio as media attachments
    num_media = int(NumMedia) if NumMedia.isdigit() else 0
    if num_media > 0 and MediaContentType0.startswith("audio/"):
        log.info("WhatsApp voice note from %s (%s)", sender, MediaContentType0)
        transcript = await _transcribe_voice_note(MediaUrl0, MediaContentType0)
        if transcript:
            user_msg = transcript
            is_voice = True
        else:
            twiml = MessagingResponse()
            twiml.message("🎤 Sorry, I couldn't understand that voice note. Could you try again or type your question?")
            return PlainTextResponse(str(twiml), media_type="application/xml")

    log.info("WhatsApp from %s%s: %s", sender, " (voice)" if is_voice else "", user_msg[:80])

    if not user_msg:
        twiml = MessagingResponse()
        twiml.message("Please send a message to get started! Ask me anything about insurance products.")
        return PlainTextResponse(str(twiml), media_type="application/xml")

    # Get conversation history for this phone number
    history = wa_conversations.get(sender, [])

    # Special commands
    if user_msg.lower() in ("reset", "clear", "new chat", "/reset"):
        wa_conversations.pop(sender, None)
        twiml = MessagingResponse()
        twiml.message("🔄 Conversation cleared! Ask me a fresh question.")
        return PlainTextResponse(str(twiml), media_type="application/xml")

    try:
        # Use the non-streaming chat function
        result = chat(user_msg, history)
        response_text = result["response"]

        # Update conversation history (keep last 6 turns)
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": response_text})
        wa_conversations[sender] = history[-12:]  # 6 turns × 2

        # Convert markdown to WhatsApp-friendly format
        wa_text = ""
        if is_voice:
            wa_text = f"🎤 _I heard:_ \"{user_msg}\"\n\n"
        wa_text += _strip_markdown(response_text)

        # Add follow-up suggestions if available
        followups = result.get("followups", [])
        if followups:
            wa_text += "\n\n📌 *You can also ask:*"
            for i, fq in enumerate(followups[:3], 1):
                wa_text += f"\n{i}. {fq}"

        # Split into WhatsApp-sized chunks and send
        parts = _split_message(wa_text)
        twiml = MessagingResponse()
        for part in parts:
            twiml.message(part)

        return PlainTextResponse(str(twiml), media_type="application/xml")

    except Exception as e:
        log.error("WhatsApp chat error: %s", str(e), exc_info=True)
        twiml = MessagingResponse()
        twiml.message("Sorry, I ran into an error. Please try again in a moment.")
        return PlainTextResponse(str(twiml), media_type="application/xml")
