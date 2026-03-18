import os
import uuid
import json
from pathlib import Path
from typing import Optional, Dict, List, Any

import anthropic
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response, StreamingResponse, FileResponse
from pydantic import BaseModel
import aiofiles

app = FastAPI(title="Asistente de Contratos de Locación")

# Directories
KNOWLEDGE_BASE_DIR = Path("knowledge_base")
KNOWLEDGE_BASE_DIR.mkdir(exist_ok=True)
Path("static").mkdir(exist_ok=True)

# In-memory session storage {session_id: [message_dicts]}
sessions: Dict[str, List[Dict[str, Any]]] = {}

# Anthropic client
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

MAX_KB_CHARS = 60_000

SYSTEM_PROMPT_TEMPLATE = """Sos un abogado especialista en contratos de locación en Argentina. \
Tu misión es guiar al usuario para confeccionar un contrato de locación válido, \
cumpliendo con la legislación vigente.

**TU ROL:**
- Recopilar todos los datos necesarios de manera conversacional y ordenada.
- Asesorar brevemente sobre aspectos legales relevantes cuando corresponda.
- Generar el contrato completo una vez que dispongas de toda la información.

**DATOS QUE DEBÉS RECOPILAR:**

Grupo 1 — Locador/a (propietario/a):
• Nombre y apellido completo
• DNI o CUIT/CUIL
• Domicilio real

Grupo 2 — Locatario/s (inquilino/s):
• Nombre y apellido completo de cada uno
• DNI de cada uno
• Domicilio actual

Grupo 3 — Garante/s (si los hay):
• Nombre y apellido completo
• DNI
• Bien inmueble que ofrece en garantía y su domicilio

Grupo 4 — El inmueble:
• Domicilio completo (calle, número, piso/depto, localidad, provincia)
• Descripción (tipo: PH, departamento, casa; superficie aprox.; ambientes; características relevantes)
• Destino (vivienda familiar o comercial)

Grupo 5 — Condiciones económicas y temporales:
• Monto del alquiler mensual inicial (en pesos argentinos)
• Fecha de inicio
• Duración en meses (mínimo 24 meses para vivienda según Ley 27.551)
• Día de pago mensual
• Monto del depósito de garantía (equivalente a cuántos meses de alquiler)
• Índice de actualización (el ICL — Índice de Contratos de Locación del BCRA — es el legal para vivienda)

**BASE DE CONOCIMIENTO:**
{knowledge_base_section}

**CÓMO PROCEDER:**
1. Saludá al usuario, presentate y explicá brevemente el proceso.
2. Pedí los datos en grupos lógicos; confirmá cada grupo antes de pasar al siguiente.
3. Cuando tengas TODOS los datos, indicá que vas a generar el contrato.
4. Generá el contrato completo con todas las cláusulas, en lenguaje jurídico claro.

**FORMATO DEL CONTRATO:**
Delimitá el contrato exactamente así (sin cambiar los marcadores):

=== CONTRATO DE LOCACIÓN ===
[texto completo del contrato]
=== FIN DEL CONTRATO ===

El contrato debe cumplir con la Ley 27.551, el Decreto 320/2020 (si corresponde) \
y el Código Civil y Comercial de la Nación. Incluí: encabezado, partes, objeto, \
plazo, precio, forma de pago, depósito, obligaciones de cada parte, cláusulas de \
rescisión, jurisdicción y firmas.

Escribí siempre en español rioplatense. Sé profesional y accesible."""


def load_knowledge_base() -> str:
    """Load and concatenate all knowledge base files."""
    parts: List[str] = []
    for path in sorted(KNOWLEDGE_BASE_DIR.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                text = path.read_text(encoding="utf-8", errors="replace")
                parts.append(f"--- {path.name} ---\n{text}")
            elif suffix == ".pdf":
                try:
                    import pypdf
                    with open(path, "rb") as f:
                        reader = pypdf.PdfReader(f)
                        text = "\n".join(
                            page.extract_text() or "" for page in reader.pages
                        )
                    parts.append(f"--- {path.name} ---\n{text}")
                except ImportError:
                    parts.append(f"--- {path.name} (instalar pypdf para leer PDFs) ---")
            elif suffix == ".docx":
                try:
                    from docx import Document  # type: ignore
                    doc = Document(path)
                    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
                    parts.append(f"--- {path.name} ---\n{text}")
                except ImportError:
                    parts.append(f"--- {path.name} (instalar python-docx para leer DOCX) ---")
        except Exception as exc:
            parts.append(f"--- {path.name} (error al leer: {exc}) ---")

    if not parts:
        return ""
    full = "\n\n".join(parts)
    if len(full) > MAX_KB_CHARS:
        full = full[:MAX_KB_CHARS] + f"\n\n[Contenido truncado. Total: {len(full)} caracteres]"
    return full


def build_system_prompt() -> str:
    kb = load_knowledge_base()
    if kb:
        kb_section = (
            "Tenés acceso a la siguiente documentación (legislación y/o modelo de contrato):\n\n" + kb
        )
    else:
        kb_section = (
            "No hay archivos en la base de conocimiento. "
            "Trabajá con tu conocimiento de la legislación argentina vigente: "
            "Ley 27.551 de Alquileres, Código Civil y Comercial, y demás normas aplicables."
        )
    return SYSTEM_PROMPT_TEMPLATE.format(knowledge_base_section=kb_section)


def content_to_text(content: Any) -> str:
    """Extract plain text from message content (string or list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            (b.get("text", "") if isinstance(b, dict) else getattr(b, "text", ""))
            for b in content
            if (isinstance(b, dict) and b.get("type") == "text")
            or (hasattr(b, "type") and b.type == "text")
        )
    return ""


# ── Pydantic models ──────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


# ── Endpoints ────────────────────────────────────────────────────────────────

@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not client.api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY no configurada.")

    session_id = req.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]
    history.append({"role": "user", "content": req.message})
    system_prompt = build_system_prompt()

    async def generate():
        full_text = ""
        try:
            with client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=16000,
                system=system_prompt,
                messages=history,
                thinking={"type": "adaptive"},
            ) as stream:
                for text_delta in stream.text_stream:
                    full_text += text_delta
                    yield f"data: {json.dumps({'text': text_delta, 'done': False})}\n\n"

                final_msg = stream.get_final_message()

            # Serialize content blocks (including thinking) for history
            serialized: List[Dict[str, Any]] = []
            for block in final_msg.content:
                btype = block.type if hasattr(block, "type") else block.get("type", "")
                if btype == "text":
                    serialized.append({"type": "text", "text": block.text})
                elif btype == "thinking":
                    serialized.append({
                        "type": "thinking",
                        "thinking": block.thinking,
                        "signature": block.signature,
                    })
                elif btype == "redacted_thinking":
                    serialized.append({"type": "redacted_thinking", "data": block.data})

            history.append({"role": "assistant", "content": serialized})

            has_contract = "=== CONTRATO DE LOCACIÓN ===" in full_text
            yield (
                f"data: {json.dumps({'text': '', 'done': True, 'session_id': session_id, 'has_contract': has_contract})}\n\n"
            )

        except anthropic.AuthenticationError:
            msg = "Error de autenticación: verificá tu ANTHROPIC_API_KEY."
            yield f"data: {json.dumps({'text': msg, 'done': True, 'session_id': session_id, 'has_contract': False, 'error': True})}\n\n"
        except Exception as exc:
            msg = f"Error inesperado: {exc}"
            yield f"data: {json.dumps({'text': msg, 'done': True, 'session_id': session_id, 'has_contract': False, 'error': True})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/upload-knowledge")
async def upload_knowledge(file: UploadFile = File(...)):
    allowed = {".txt", ".pdf", ".docx"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado. Formatos permitidos: {', '.join(sorted(allowed))}",
        )
    safe_name = Path(file.filename).name
    dest = KNOWLEDGE_BASE_DIR / safe_name
    content = await file.read()
    async with aiofiles.open(dest, "wb") as f:
        await f.write(content)
    return {"message": f"'{safe_name}' cargado exitosamente", "filename": safe_name, "size": len(content)}


@app.get("/api/knowledge-files")
async def list_knowledge_files():
    files = [
        {"filename": p.name, "size": p.stat().st_size}
        for p in sorted(KNOWLEDGE_BASE_DIR.iterdir())
        if p.is_file() and p.suffix.lower() in {".txt", ".pdf", ".docx"}
    ]
    return {"files": files}


@app.delete("/api/knowledge-files/{filename}")
async def delete_knowledge_file(filename: str):
    safe = Path(filename).name
    path = KNOWLEDGE_BASE_DIR / safe
    if not path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
    path.unlink()
    return {"message": f"'{safe}' eliminado"}


@app.get("/api/extract-contract/{session_id}")
async def extract_contract(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")

    OPEN_MARKER = "=== CONTRATO DE LOCACIÓN ==="
    CLOSE_MARKER = "=== FIN DEL CONTRATO ==="

    for msg in reversed(sessions[session_id]):
        if msg["role"] != "assistant":
            continue
        text = content_to_text(msg["content"])
        start = text.find(OPEN_MARKER)
        if start == -1:
            continue
        end = text.find(CLOSE_MARKER)
        contract = text[start: end + len(CLOSE_MARKER)] if end != -1 else text[start:]
        return Response(
            content=contract.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="contrato_locacion.txt"'},
        )

    raise HTTPException(status_code=404, detail="No se encontró ningún contrato en esta sesión.")


@app.delete("/api/sessions/{session_id}")
async def clear_session(session_id: str):
    sessions.pop(session_id, None)
    return {"message": "Sesión reiniciada"}


# ── Static + root ─────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
