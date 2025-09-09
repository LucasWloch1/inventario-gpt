# app.py
import os, tempfile
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, FileResponse
from fastapi.staticfiles import StaticFiles   # ⬅️ NUEVO
from dotenv import load_dotenv
from extractor import extract
from clasificar_y_sumar import clasificar_y_sumar

load_dotenv()
app = FastAPI(title="Inventario GPT (híbrido)")

# ⬇️ NUEVO: servir archivos estáticos desde /static (style.css, app.js, imágenes)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def home():
    # Servimos tu HTML (asegurate de que existe static/index.html)
    return open("static/index.html", encoding="utf-8").read()

@app.post("/procesar", response_class=PlainTextResponse)
async def procesar(file: UploadFile):
    if not file.filename.lower().endswith((".docx", ".txt")):
        raise HTTPException(status_code=400, detail="Subí un .docx o .txt")
    # guardar temporal
    ext = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    # 1) extraer a raw.csv
    extract(tmp_path, "raw.csv")
    # 2) clasificar + sumar
    reporte = clasificar_y_sumar("raw.csv", "catalogo.json")
    return reporte
