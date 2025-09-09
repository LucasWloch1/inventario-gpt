# clasificar_y_sumar.py
import os, json, csv, math, re, unicodedata
from collections import defaultdict
from typing import List, Dict, Any, Tuple
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("Falta OPENAI_API_KEY en el entorno (.env).")

client = OpenAI(api_key=API_KEY)

# Orden fijo de grupos
ORDER = ["MESAS", "SILLONES", "SILLAS", "BANQUETAS", "EXTRAS", "EQUIPOS (TELEVISORES)"]

# =============== util: normalización/match insensible a caso/acentos ===============
def _norm_key(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")  # quita tildes
    s = s.replace("”", '"').replace("“", '"').replace("'", "").replace("’", "")
    s = re.sub(r"\s+", " ", s)
    return s

def _find_cat_real(cat_pred: str, catalogo_categorias: List[str]) -> str:
    key = _norm_key(cat_pred)
    for c in catalogo_categorias:
        if _norm_key(c) == key:
            return c
    return ""

# ===================== PREPROCESADO =====================
_re_spaces = re.compile(r"\s+")

def _norm_ws(s: str) -> str:
    return _re_spaces.sub(" ", s.strip())

def _lower_no_punct(s: str) -> str:
    s = _norm_ws(s).lower()
    # normaliza comillas
    s = s.replace("”", '"').replace("“", '"').replace("''", '"').replace("´", "'")
    # borra puntuación suave (.,;:) que molesta en coincidencias
    s = re.sub(r"[.,;:]+", " ", s)
    # contrae espacios otra vez
    s = _norm_ws(s)
    return s


def _replace_accents_basic(s: str) -> str:
    repl = {"á":"a","é":"e","í":"i","ó":"o","ú":"u","ñ":"n"}
    return "".join(repl.get(ch, ch) for ch in s)

def _singularize_basic(s: str) -> str:
    # singulariza palabras comunes (borde palabra)
    pairs = [
        (r"\bsillas\b", "silla"),
        (r"\bbanquetas\b", "banqueta"),
        (r"\bmesas\b", "mesa"),
        (r"\bestanterias\b", "estanteria"),
        (r"\bestanterías\b", "estanteria"),
        (r"\bestantería\b", "estanteria"),
        (r"\bestanteria\.\b", "estanteria"),
        (r"\bpercheros\b", "perchero"),
        (r"\bpuffs\b", "puff"),
        (r"\bsillones\b", "sillon"),
        (r"\bratonas\b", "ratona"),
        (r"\btvs\b", "tv"),
        (r"\bnordicas\b", "nordica"),
        (r"\bcuadradas\b", "cuadrada"),
        (r"\bblancas\b", "blanco"),
        (r"\bblancos\b", "blanco"),
        (r"\bnegras\b", "negro"),
        (r"\bnegros\b", "negro"),
    ]
    for pat, rep in pairs:
        s = re.sub(pat, rep, s)
    return s

def _expand_abbrev_color(s: str) -> str:
    # bl, bl., blc, bca, bco => "blanco"
    s = re.sub(r"\bblc\b\.?", "blanco", s)
    s = re.sub(r"\bbco\b\.?", "blanco", s)
    s = re.sub(r"\bbca\b\.?", "blanco", s)
    s = re.sub(r"\bbl\b\.?", "blanco", s)
    # unificar genero/numero a "blanco"
    s = re.sub(r"\bblanca(s)?\b", "blanco", s)
    s = re.sub(r"\bblancos?\b", "blanco", s)
    return s

def _tv_normalize(s: str) -> str:
    # "led/tv/televisor/smart/lcd" -> "tv"
    s = re.sub(r"\b(smart|televisor|tv|led|lcd)\b", "tv", s)
    s = s.replace("tv led", "tv").replace("tv lcd", "tv")
    s = s.replace("tv de ", "tv ")

    # TOUCH 55 -> categoría específica
    if re.search(r"\btouch\b", s) and re.search(r"\btv\b.*\b55\b", s):
        return "TV 55 touch"

    # tamaños que manejás: 43/49/50/55/65/75/85/98
    m = re.search(r'\b(43|49|50|55|65|75|85|98)\b', s)
    if m and 'tv' in s:
        size = m.group(1)
        # 49 y 98 aceptan "vertical"
        if size in {"49", "98"} and "vertical" in s:
            return f"TV {size} vertical"
        return f"TV {size}"

    return s


def _heladera_normalize(s: str) -> str:
    if "heladera" in s:
        # heladera grande -> familiar (tu decisión)
        if re.search(r"\bheladera\s+grande\b", s):
            return "heladera familiar"
        # "Heladera bajo mesada a la vista" -> "heladera bajo mesada vista"
        if re.search(r"\bheladera\b.*\bbajo\s+mesada\b.*\ba\s+la\s+vista\b", s, flags=re.IGNORECASE):
            return "heladera bajo mesada vista"
        if "b/m" in s or "b / m" in s or "bajomesada" in s or "bajo mesada" in s:
            if "vista" in s:
                return "heladera bajo mesada vista"
            return "heladera bajo mesada"
        if "con freezer" in s:
            return "heladera con freezer"
        if "familiar" in s:
            return "heladera familiar"
    return s

def _mesa_rules(s: str) -> str:

    # --- Mesas altas Eames (incluye "modelo Eammes"/"Eammes blancas") ---
    if re.search(r"\bmesa(?:s)?\s+alta(?:s)?\b.*\b(eammes|eames)\b", s, flags=re.IGNORECASE):
        return "mesa eames blanco"

    # --- Ratona 60x80 vidrio -> mesa 60x80 vidrio ---
    if re.search(r"\bratona\b.*\b60\s*x\s*80\b.*\bvidrio\b", s, flags=re.IGNORECASE):
        return "mesa 60x80 vidrio"
    # --- ratona Tulum -> categoría ---
    if re.search(r"\bratona\b.*\btulum\b", s, flags=re.IGNORECASE):
        return "mesa ratona Tulum"

    # --- ratona 60x60 bca -> mesa 60x60 blanco (ANTES la dejábamos UNMAPPED) ---
    if re.search(r"\bratona\b.*\b60\s*x\s*60\b", s, flags=re.IGNORECASE):
        return "mesa 60x60 blanco"

    # --- ratona 80x80 bca -> mesa 80x80 blanco (ANTES la dejábamos UNMAPPED) ---
    if re.search(r"\bratona\b.*\b80\s*x\s*80\b", s, flags=re.IGNORECASE):
        return "mesa 80x80 blanco"


    # --- Mesas "alta" con modelo específico: Eames / Nórdica / Bombo ---
    # Prioridad > que "mesa alta blanco" genérica
    if re.search(r"\bmesa(?:s)?\s+alta(?:s)?\b.*\beames\b", s, flags=re.IGNORECASE):
        return "mesa eames blanco"
    if re.search(r"\bmesa(?:s)?\s+alta(?:s)?\b.*\bn[oó]rdic[ao]\b", s, flags=re.IGNORECASE):
        return "mesa nordica blanco"
    if re.search(r"\bmesa(?:s)?\s+alta(?:s)?\b.*\bbombo\b", s, flags=re.IGNORECASE):
        return "mesa bombo blanco"

    
    # Mesas medianas Ø60 => "mesa mediana blanco" (regla global)
    if "mesa mediana" in s and (re.search(r"\b60\b", s) or " o60" in s or " ø60" in s):
        return "mesa mediana blanco"

    # Mesas medianas 90 cm / circular 0,90 => "mesa mediana Ø90 blanca"
    if re.search(r"\bmesa\b.*\bcircular\b.*\b0[,\.]?90\b", s):
        return "mesa mediana Ø90 blanca"
    s = re.sub(r"\bmesa\s+mediana\s*o\s*90\b", "mesa mediana Ø90 blanca", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmesa\s+medianao\s*90\b", "mesa mediana Ø90 blanca", s, flags=re.IGNORECASE)
    if re.search(r"\bmesa mediana\b.*\b90\s*cm\b", s):
        return "mesa mediana Ø90 blanca"

    # Mesas altas nórdicas 60x60 -> UNMAPPED (tu decisión)
    if "mesa alta" in s and ("nordica" in s or "nórdica" in s) and re.search(r"\b60\s*x\s*60\b", s):
        return "__FORCE_UNMAPPED__:mesa_alta_nordica_60x60"

    # Mesas altas (sin especificar o con vidrio)
    if "mesa alta" in s:
        if "vidrio" in s:
            return "mesa alta vidrio"
        return "mesa alta blanco"

    # Mesas bajas / de bar -> UNMAPPED (tu decisión)
    if re.search(r"\bmesa(s)? baja(s)?\b", s) or re.search(r"\bmesa(s)? de bar\b", s):
        return "__FORCE_UNMAPPED__:mesas_bajas_o_bar"
    # mesa circular diámetro 0,90 -> mesa mediana Ø90 blanca
    if re.search(r"\bmesa\b.*\bcircular\b.*\b0[\s,\.]?90\b", s):
        return "mesa mediana Ø90 blanca"

    # MESA medianaO90 (sin espacio) -> mesa mediana Ø90 blanca
    s = re.sub(r"\bmesa\s+medianao\s*90\b", "mesa mediana Ø90 blanca", s, flags=re.IGNORECASE)

    # ratona blanca (sin medida/forma) -> UNMAPPED
    if re.search(r"\bratona\b", s) and re.search(r"\bblanc[oa]\b", s) and not re.search(r"(o|ø)\s*60|\b\d{2}\s*x\s*\d{2}|redonda|cuadrada|rectangular", s):
        return "__FORCE_UNMAPPED__:ratona_blanca_sin_medida"

    # MESAS BLANCA ALTURA SILLA -> UNMAPPED (no sabemos si es mediana/Ø60/etc.)
    if re.search(r"\bmesa[s]?\b.*\bblanc[oa]\b.*\baltura\s+silla\b", s):
        return "__FORCE_UNMAPPED__:mesa_altura_silla_sin_categoria"

    # Ratonas: Ø60 → mesa ratona redonda (blanca por defecto)
    if re.search(r"\bratona\b.*(?:o|ø)\s*60\b", s):
        return "mesa ratona redonda blanco"
    # mesa ratona negra redonda
    if re.search(r"\bmesa\s+ratona\b.*\bnegra\b.*\bredonda\b", s):
        return "mesa ratona redonda negro"
    
    # ratona de vidrio sin medida -> UNMAPPED
    if "ratona de vidrio" in s and not re.search(r"\b\d{2}\s*x\s*\d{2}\b", s):
        return "__FORCE_UNMAPPED__:ratona_vidrio_sin_medida"
    # mesa ratona + vidrio + diámetro 60 -> UNMAPPED
    if "mesa ratona" in s and "vidrio" in s and (("diametro 60" in s) or ("diámetro 60" in s)):
        return "__FORCE_UNMAPPED__:ratona_vidrio_diametro60"
   
    # ratona LC10 vidrio -> UNMAPPED
    if re.search(r"\bratona\b.*\blc10\b.*\bvidrio\b", s):
        return "__FORCE_UNMAPPED__:ratona_lc10_vidrio_sin_categoria"

    # Ø redondas genéricas
    if "mesa" in s and (" o60" in s or " ø60" in s):
        if "vidrio" in s:
            return "mesa Ø60 vidrio"
        return "mesa Ø60 blanco"

    return s

def _arania_rules(s: str) -> str:
    # araña/arana -> banqueta araña (blanco por defecto salvo "negr")
    if re.search(r"\baran?a\b", s) or "banq arana" in s or "banq  arana" in s or "banq araña" in s:
        if "negr" in s:
            return "banqueta araña negro"
        return "banqueta araña blanco"
    return s

def _lc_rules(s: str) -> str:
    s2 = (
        s.replace("lcx3", "lc 3x1")
         .replace("lc3x1", "lc 3x1")
         .replace("lc x3", "lc 3x1")
         .replace("lc2x1", "lc 2x1")
         .replace("lc 2x1", "lc 2x1")
         .replace("lc2 x1", "lc 2x1")
         .replace("lc2x2", "lc 2x2")
         .replace("lc 2x2", "lc 2x2")
         .replace("lc2 x2", "lc 2x2")
    )

    # LC 3x1
    if "sillon lc 3x1" in s2 or "lc 3x1" in s2:
        return "sillon lc 3x1 blanco"

    # LC 2x1
    if "sillon lc 2x1" in s2 or "lc 2x1" in s2:
        return "sillon lc 2x1 blanco"

    # LC 2x2 (EXISTE en catálogo)
    if "sillon lc 2x2" in s2 or "lc 2x2" in s2:
        return "sillon lc 2x2 blanco"

    # Ambiguos
    if "sillon lc de 2 cuerpos" in s2:
        return "__FORCE_UNMAPPED__:lc_2_cuerpos_ambiguo"
    if "sillon lcx3 blc" in s or "sillon lc x3 blc" in s or "lcx3 blc" in s:
        return "__FORCE_UNMAPPED__:lcx3_ambiguo"
    if re.search(r"\blc\s*x\s*1\b", s) or re.search(r"\blcx1\b", s):
        return "__FORCE_UNMAPPED__:lcx1_ambiguo"
    if re.search(r"\blc\s*x\s*2\b", s) or re.search(r"\blcx2\b", s):
        return "__FORCE_UNMAPPED__:lcx2_ambiguo"

    return s


def _otros_alias(s: str) -> str:
    # --- Silla SMILE -> categoría (dejar de UNMAPPED) ---
    s = re.sub(r"\bsilla\s+smile\b", "silla smile blanco", s, flags=re.IGNORECASE)

    # --- "MESA DETRABAJO 120" / "mesa de trabajo 120" -> escritorio 120 blanco ---
    if re.search(r"\bmesa\s*(de\s*trabajo|detrabajo)\b.*\b120\b", s, flags=re.IGNORECASE):
        return "escritorio 120 blanco"
    

    # --- "escritorio para depósito" -> escritorio 120 blanco ---
    if re.search(r"\bescritorio\b.*\bpara\b.*\bdeposito\b", s, flags=re.IGNORECASE):
        return "escritorio 120 blanco"

    # --- Matafuegos: ahora categoría "matafuegos" ---
    # primero uno específico (abc/5kg/etc.), luego el genérico
    s = re.sub(r"\bmatafuegos?\b\s*(abc)?\s*(de)?\s*\d+\s*kg\b", "matafuegos", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmatafuegos?\b", "matafuegos", s, flags=re.IGNORECASE)

    # --- AD150 de 2/1 cuerpos -> categorías ---
    # (cubre "ad 150", "ad150", con/ sin espacios)
    if re.search(r"\bad\s*150\b.*\b2\s*cuerp", s, flags=re.IGNORECASE):
        return "sillon AD doble blanco"
    if re.search(r"\bad\s*150\b.*\b1\s*cuerp", s, flags=re.IGNORECASE):
        return "sillon AD blanco"
    # --- Poltrona WEF -> categoría ---
    if re.search(r"\bpoltrona\b.*\bwef\b", s, flags=re.IGNORECASE):
        return "sillon WEF"
        # --- MILO WOOD / MILOWOOD -> banqueta milowood blanco ---
    # normalizamos escrituras "milo wood" -> "milowood" (solo para facilitar regex)
    s = re.sub(r"\bmilo\s*wood\b", "milowood", s, flags=re.IGNORECASE)

    # banq/banqueta + milowood -> categoría
    s = re.sub(r"\bbanq(?:uetas?)?\s+milowood\b", "banqueta milowood blanco", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbanqueta\s+milowood\b", "banqueta milowood blanco", s, flags=re.IGNORECASE)

    # taburetes + milowood -> categoría
    s = re.sub(r"\btaburetes?\s+milowood\b", "banqueta milowood blanco", s, flags=re.IGNORECASE)

    # BANQUETA MILO WOOD (ya normalizado arriba a 'milowood') -> categoría
    s = re.sub(r"\bbanqueta\s+milowood\b", "banqueta milowood blanco", s, flags=re.IGNORECASE)

    # Fallback por si queda 'milowood' suelto con intención de banqueta
    if re.search(r"\bmilowood\b", s, flags=re.IGNORECASE) and re.search(r"\b(banq(?:ueta)?s?|taburetes?)\b", s, flags=re.IGNORECASE):
        s = re.sub(r"\bmilowood\b", "banqueta milowood blanco", s, flags=re.IGNORECASE)

    # --- EAMMES/EAMES (incluye 'modelo') -> banqueta eames blanco ---
    # normaliza el typo EAMMES -> EAMES
    s = re.sub(r"\beammes\b", "eames", s, flags=re.IGNORECASE)

    # 'taburetes modelo eames' / 'taburetes eames' -> banqueta eames blanco
    s = re.sub(r"\btaburetes?\s+(modelo\s+)?eames\b", "banqueta eames blanco", s, flags=re.IGNORECASE)
    # --- Taburetes curvi (con o sin 'blancos') -> banqueta curvi blanco ---
    s = re.sub(r"\btaburetes?\s+curvi(?:\s+blanc[oa]s?)?\b", "banqueta curvi blanco", s, flags=re.IGNORECASE)

    # Fallback: 'curvis' suelto (si NO dice 'nuevos') -> banqueta curvi blanco
    if re.search(r"\bcurvis?\b", s, flags=re.IGNORECASE) and not re.search(r"\bnuev[oa]s?\b", s, flags=re.IGNORECASE):
        s = re.sub(r"\bcurvis?\b", "banqueta curvi blanco", s, flags=re.IGNORECASE)

    # --- FRIDA ---
    # Cualquier "frida" (incl. "sillones frida wood negros") -> UNMAPPED
    if re.search(r"\bfrida\b", s, flags=re.IGNORECASE):
        return "sillon frida"


    

    # --- DISPENSER x BIDONES (variantes sin espacio: "DISPENSERC/2 BID") ---
    if re.search(r"\bdispenserc?\s*/\s*\d+\s*bid\b", s, flags=re.IGNORECASE):
        return "__FORCE_UNMAPPED__:dispenser_sin_categoria"

    

    # --- SILLON(ES) TULUM ---
    if re.search(r"\bsillones?\s+tulum\b", s, flags=re.IGNORECASE):
        return "sillon Tulum"

    # --- YPF ---
    # sillones nordicos ypf / sillon nordicos ypf -> sillon ypf blanco
    if re.search(r"\bsillones?\s+nordic[oa]s?\s+ypf\b", s, flags=re.IGNORECASE) or re.search(r"\bsillon\s+nordic[oa]s?\s+ypf\b", s, flags=re.IGNORECASE):
        return "sillon ypf"
    # sillones ypf -> sillon ypf blanco
    if re.search(r"\bsillones?\s+ypf\b", s, flags=re.IGNORECASE):
        return "sillon ypf"
    # mesa ratona ypf / ratona ypf -> mesa ratona ypf
    if re.search(r"\bmesa\s+ratona\b.*\bypf\b", s, flags=re.IGNORECASE) or re.search(r"\bratona\b.*\bypf\b", s, flags=re.IGNORECASE):
        return "mesa ratona ypf"

    # --- PAULIN ---
    # PAULIN BLC -> sillon paulin blanco
    s = re.sub(r"\bpaulin\s+blc\b", "sillon paulin blanco", s, flags=re.IGNORECASE)
    # SILLONES paulin gris -> sillon paulin gris
    if re.search(r"\bsillones?\s+paulin\b", s, flags=re.IGNORECASE) and re.search(r"\bgris\b", s, flags=re.IGNORECASE):
        return "sillon paulin gris"

    # --- CURVI ---
    # "taburetes curvi blancos" -> banqueta curvi blanco
    s = re.sub(r"\btaburetes?\s+curvi\b", "banqueta curvi blanco", s, flags=re.IGNORECASE)
    # curvis (sin 'nuevos') ya lo mapeamos a banqueta curvi blanco en otra regla
    
    # =========================
    # 1) CASOS FORZADOS UNMAPPED
    # =========================

    if re.search(r"\bmesa\b.*\bde\s*trabajo\b", s, flags=re.IGNORECASE):
         return "__FORCE_UNMAPPED__:mesa_trabajo_sin_categoria"

    # Curvi blancos NUEVOS -> UNMAPPED (querés visibilidad)
    if re.search(r"\bcurvi\b", s) and re.search(r"\bnuev[oa]s?\b", s):
        return "__FORCE_UNMAPPED__:curvi_blancos_nuevos"

    # Brno "planchuela blancos" -> UNMAPPED (lo querés revisar)
    if re.search(r"\bbrnos?\s+planchuela\s+blanc[oa]s?\b", s):
        return "__FORCE_UNMAPPED__:brno_planchuela_revisar"


    # Pantallas LED / pitch / medidas físicas -> UNMAPPED
    if re.search(r"\bpantallas?\b", s) or re.search(r"\bpantalla\b.*\bled\b", s):
        return "__FORCE_UNMAPPED__:pantallas_led_sin_categoria"

    # Dispenser por bidones / variantes -> UNMAPPED
    if re.search(r"\bdispenser\b", s) and re.search(r"\b(bid|bidon(?:es)?|f/c|c/\s*\d+\s*bid)\b", s):
        return "__FORCE_UNMAPPED__:dispenser_sin_categoria"
    # Bidones sueltos -> UNMAPPED
    if re.search(r"\bbidones?\b", s):
        return "__FORCE_UNMAPPED__:bidones_sin_categoria"



    # Mesa plegable catering con mantel -> UNMAPPED
    if re.search(r"\bmesa\b.*\bplegable\b.*\bcatering\b.*\bmantel\b", s):
        return "__FORCE_UNMAPPED__:mesa_plegable_catering_con_mantel"


    # Guardados chicos NEGROS -> guardado negro
    if re.search(r"\bguardados?\s+chicos\b", s) and re.search(r"\bnegr[oa]s?\b", s):
        return "guardado negro"

    # banq "ver" (abreviatura desconocida) -> UNMAPPED
    if re.search(r"\bbanq(?:uetas?)?\s+ver\b", s):
        return "__FORCE_UNMAPPED__:banq_ver_sin_categoria"

    # YPF con "mesa baja" (si alguna vez aparece) -> UNMAPPED
    if re.search(r"\bsillon(?:es)?\s+ypf\b.*\bmesa\s+baja\b", s):
        return "__FORCE_UNMAPPED__:ypf_con_mesa_baja"

    # Ambigüedad Tulum "5 O 6" -> UNMAPPED
    if re.search(r'\b\d+\b.*\b[oO]\b.*\b\d+\b', s) and "tulum" in s:
        return "__FORCE_UNMAPPED__:tulum_ambig_5_o_6"

    # Locker/loker 12 casilleros -> UNMAPPED
    if re.search(r"\blok?er\b.*\b12\b.*\bcasilleros\b", s):
        return "__FORCE_UNMAPPED__:locker_12_casilleros"

    # =========================
    # 2) NORMALIZACIONES / MAPEOS
    # =========================

    # Horno eléctrico -> categoría directa
    s = re.sub(r"\bhorn[oa]\s+electric[oa]\b", "horno electrico", s)

    # Estantería(s): genérica -> estanteria metalica ; plafo -> estantería plafo
    if re.fullmatch(r"estanteria\.?", s) or re.fullmatch(r"estanteria", s):
        return "estanteria metalica"
    s = re.sub(r"\bestanterias?\s+plafo\b", "estantería plafo", s)

    # Perchero
    s = s.replace("perch trineo", "perchero trineo")

    # Guardados chicos (sin "negros") / módulo guardado -> guardado
    s = re.sub(r"\bguardados?\s+chicos\b", "guardado", s)
    s = re.sub(r"\bmodulo\s+guardado\b", "guardado", s)

    # Cesto de basura / papeleros -> tacho de basura
    s = re.sub(r"\bcesto\s+de\s+basura\b", "tacho de basura", s)
    s = re.sub(r"\bpapeleros?\b", "cesto", s)

    # Frigobar (normalización escrita)
    s = re.sub(r"\bfrigo\s*bar\b", "frigobar", s)

    # Brno variantes -> silla brno blanco
    s = re.sub(r"\bbrno\s*(?:blc|bl|bco|bca|blanco)\b", "silla brno blanco", s)

    # Lem -> banqueta lem blanco
    s = re.sub(r"\btaburetes?\s+lem\b", "banqueta lem blanco", s)
    s = re.sub(r"\blem\b", "banqueta lem blanco", s)

    # EAMMES (typo) -> EAMES
    s = re.sub(r"\beammes\b", "eames", s)

    # Eames: taburetes -> banqueta; sillas -> silla (blanco por defecto)
    s = re.sub(r"\btaburetes?\s+eames\b", "banqueta eames blanco", s)
    s = re.sub(r"\bsillas?\s+eames(\s+blanco)?\b", "silla eames blanco", s)

    # banq tulum -> banqueta tulum blanco
    s = re.sub(r"\bbanq(?:uetas?)?\s+tulum\b", "banqueta tulum blanco", s)

    # MILO WOOD / MILOWOOD -> banqueta milowood blanco
    s = re.sub(r"\bmilo\s*wood\b", "milowood", s)
    s = re.sub(r"\bbanq(?:uetas?)?\s+milowood\b", "banqueta milowood blanco", s)
    s = re.sub(r"\btaburetes?\s+milowood\b", "banqueta milowood blanco", s)
    s = re.sub(r"\bbanqueta\s+milo\s*wood\b", "banqueta milowood blanco", s)

    # Tolix -> banqueta tolix blanco
    s = re.sub(r"\bbanq(?:uetas?)?\s+tolix\s+blanc[oa]s?\b", "banqueta tolix blanco", s)

    # Curvi/Jody negras -> negro (existen en catálogo)
    s = re.sub(r"\bbanq(?:uetas?)?\s+curvi\s+negr[ao]s?\b", "banqueta curvi negro", s)
    s = re.sub(r"\bbanq(?:uetas?)?\s+jody\s+negr[ao]s?\b", "banqueta jody negro", s)

    # Curvi genérico (sin "nuevos") -> banqueta curvi blanco
    if re.search(r"\bcurvis?\b", s) and not re.search(r"\bnuev[oa]s?\b", s):
        s = re.sub(r"\bcurvis?\b", "banqueta curvi blanco", s)

    # Sillas Paris/Tulum (plural/femenino -> singular/masc) -> blanco
    s = re.sub(r"\bsillas?\s+paris(\s+blanco)?\b", "silla paris blanco", s)
    s = re.sub(r"\bsillas?\s+tulum\b", "silla tulum blanco", s)
    # (si querés también mapear "paris negras" a "silla paris negro", agregamos una línea aparte)

    # Butacón con apoyabrazos (incluye abreviaturas)
    s = re.sub(r"\bbutacones?\s+con\s+apoyabrazos\b", "butacon con apoyabrazos blanco", s)
    s = re.sub(r"\bbut\s*c/\s*apoya\b.*", "butacon con apoyabrazos blanco", s)
    s = re.sub(r"\bbutacon\s*con\s*apoya(?:bra?so)?\s*blanc[oa]\b", "butacon con apoyabrazos blanco", s)

    # YPF: sillones / mesa ratona
    if re.search(r"\bsillones?\s+nordic[oa]s?\s+ypf\b", s):
        return "sillon ypf blanco"
    if re.search(r"\bsillones?\s+ypf\b", s):
        return "sillon ypf blanco"
    if re.search(r"\bmesa\s+ratona\b.*\bypf\b", s):
        return "mesa ratona ypf blanca"

    return s

def normalizar_descripcion(desc_original: str) -> Tuple[str, bool, str]:
    """
    Devuelve:
      - descripcion_normalizada (puede ser ya una categoría exacta),
      - force_unmapped (bool),
      - motivo_force (str)
    """
    s0 = desc_original
    s = _lower_no_punct(s0)
    s = _replace_accents_basic(s)
    s = _singularize_basic(s)
    s = _expand_abbrev_color(s)
    s = _tv_normalize(s)
    s = _heladera_normalize(s)

    # Reglas de dominio
    s = _arania_rules(s)
    s = _mesa_rules(s)
    if s.startswith("__FORCE_UNMAPPED__:"):
        tag = s.split(":", 1)[1]
        return (desc_original, True, f"forzado UNMAPPED por regla ({tag})")

    s = _lc_rules(s)
    if s.startswith("__FORCE_UNMAPPED__:"):
        tag = s.split(":", 1)[1]
        return (desc_original, True, f"forzado UNMAPPED por regla ({tag})")

    s = _otros_alias(s)
    if s.startswith("__FORCE_UNMAPPED__:"):
        tag = s.split(":", 1)[1]
        return (desc_original, True, f"forzado UNMAPPED por regla ({tag})")

    # Normalizaciones a nombres de categoría exactos (sin depender del LLM)
    # Sillas
    s = re.sub(r"\bsilla\s+eames\s+blanco\b", "silla eames blanco", s)
    s = re.sub(r"\bsilla\s+paris\s+blanco\b", "silla paris blanco", s)
    s = re.sub(r"\bsilla\s+tulum\s+blanco\b", "silla tulum blanco", s)
    s = re.sub(r"\bsilla\s+brno\s+blanco\b", "silla brno blanco", s)
    # Brno blc / variantes -> silla brno blanco
    s = re.sub(r"\bbrno\s*(?:blc|bl|blanco|bco|bca)\b", "silla brno blanco", s)
    # Brno exacto (por si quedó ya normalizado)
    s = re.sub(r"\bsilla\s+brno\s+blanco\b", "silla brno blanco", s)



    # Banquetas
    s = re.sub(r"\bbanqueta\s+tulum\s+blanco\b", "banqueta tulum blanco", s)
    s = re.sub(r"\bbanqueta\s+lem\s+blanco\b", "banqueta lem blanco", s)
    s = re.sub(r"\bbanqueta\s+eames\s+blanco\b", "banqueta eames blanco", s)
    s = re.sub(r"\bbanqueta\s+curvi\s+negro\b", "banqueta curvi negro", s)
    s = re.sub(r"\bbanqueta\s+jody\s+negro\b", "banqueta jody negro", s)
    s = re.sub(r"\bbanqueta\s+arana\s+blanco\b", "banqueta arana blanco", s)
    s = s.replace("araña", "arana")  # ya quitamos tildes arriba
    # Asegurar nombres exactos (idempotentes)
    s = re.sub(r"\bbanqueta\s+milowood\s+blanco\b", "banqueta milowood blanco", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbanqueta\s+eames\s+blanco\b", "banqueta eames blanco", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbanqueta\s+curvi\s+blanco\b", "banqueta curvi blanco", s, flags=re.IGNORECASE)

    # Limpieza: evitar "blanco blanco"
    s = re.sub(r"\bblanco\s+blanco\b", "blanco", s, flags=re.IGNORECASE)


    # LC exactos
    s = re.sub(r"\bsillon\s+lc\s+3x1\s+blanco\b", "sillon lc 3x1 blanco", s)

    # Mesas exactas
    s = re.sub(r"\bmesa\s+mediana\s+blanco\b", "mesa mediana blanco", s)
    s = re.sub(r"\bmesa\s+mediana\s+ø?90\s+blanca?\b", "mesa mediana Ø90 blanca", s)
    s = re.sub(r"\bmesa\s+60x80\s+vidrio\b", "mesa 60x80 vidrio", s)
    s = re.sub(r"\bmesa\s+alta\s+vidrio\b", "mesa alta vidrio", s)
    s = re.sub(r"\bmesa\s+alta\s+blanco\b", "mesa alta blanco", s)
    s = re.sub(r"\bmesa\s+ø?60\s+blanco\b", "mesa Ø60 blanco", s)
    s = re.sub(r"\bmesa\s+ø?60\s+vidrio\b", "mesa Ø60 vidrio", s)

    # TVs exactas (sin comillas ni orientación)
    s = re.sub(r"\btv\s+43\b", "TV 43", s, flags=re.IGNORECASE)
    s = re.sub(r"\btv\s+50\b", "TV 50", s, flags=re.IGNORECASE)
    s = re.sub(r"\btv\s+55\b", "TV 55", s, flags=re.IGNORECASE)
    s = re.sub(r"\btv\s+65\b", "TV 65", s, flags=re.IGNORECASE)
    s = re.sub(r"\btv\s+75\b", "TV 75", s, flags=re.IGNORECASE)
    s = re.sub(r"\btv\s+85\b", "TV 85", s, flags=re.IGNORECASE)

    # Brno exacto (por si quedó normalizado)
    s = re.sub(r"\bsilla\s+brno\s+blanco\b", "silla brno blanco", s)

    # MiloWood exacto
    s = re.sub(r"\bbanqueta\s+milowood\s+blanco\b", "banqueta milowood blanco", s)

    # Tolix exacto
    s = re.sub(r"\bbanqueta\s+tolix\s+blanco\b", "banqueta tolix blanco", s)

    # Paulin exacto
    s = re.sub(r"\bsillon\s+paulin\s+blanco\b", "sillon paulin blanco", s)

    # Guardado exacto
    s = re.sub(r"\bguardado\b", "guardado", s)

    # TV exactos (asegurar formato final)
    s = re.sub(r"\bTV\s+49\s+vertical\b", "TV 49 vertical", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+98\s+vertical\b", "TV 98 vertical", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+49\b", "TV 49", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+98\b", "TV 98", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+55\s+touch\b", "TV 55 touch", s, flags=re.IGNORECASE)

    # Ratonas redondas exactas
    s = re.sub(r"\bmesa\s+ratona\s+redonda\s+blanco\b", "mesa ratona redonda blanco", s)
    s = re.sub(r"\bmesa\s+ratona\s+redonda\s+negro\b", "mesa ratona redonda negro", s)

    # Mesa mediana Ø90 blanca exacta
    s = re.sub(r"\bmesa\s+mediana\s+Ø?90\s+blanca\b", "mesa mediana Ø90 blanca", s)

    # Brno exacto
    s = re.sub(r"\bsilla\s+brno\s+blanco\b", "silla brno blanco", s)

    # MiloWood exacto
    s = re.sub(r"\bbanqueta\s+milowood\s+blanco\b", "banqueta milowood blanco", s)

    # Tolix exacto
    s = re.sub(r"\bbanqueta\s+tolix\s+blanco\b", "banqueta tolix blanco", s)

    # Paulin exacto
    s = re.sub(r"\bsillon\s+paulin\s+blanco\b", "sillon paulin blanco", s, flags=re.IGNORECASE)

    # Guardado exacto
    s = re.sub(r"\bguardado\b", "guardado", s)

    # TV exactos (49/98 vertical, 55 touch)
    s = re.sub(r"\bTV\s+49\s+vertical\b", "TV 49 vertical", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+98\s+vertical\b", "TV 98 vertical", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+49\b", "TV 49", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+98\b", "TV 98", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTV\s+55\s+touch\b", "TV 55 touch", s, flags=re.IGNORECASE)

    # Ratonas redondas exactas
    s = re.sub(r"\bmesa\s+ratona\s+redonda\s+blanco\b", "mesa ratona redonda blanco", s)
    s = re.sub(r"\bmesa\s+ratona\s+redonda\s+negro\b", "mesa ratona redonda negro", s)

    # Mesa mediana Ø90 blanca exacta
    s = re.sub(r"\bmesa\s+mediana\s+Ø?90\s+blanca\b", "mesa mediana Ø90 blanca", s)


    return (s, False, "")

# ===================== PROMPT / LLM =====================
def _build_prompt(items_json: List[Dict[str, Any]], catalogo_list: List[str]) -> str:
    reglas = """
ROL: Clasificador. Elegí SIEMPRE 1 categoría del catálogo o "UNMAPPED".

REGLAS ESENCIALES:
- Usá EXCLUSIVAMENTE las categorías del catálogo. Si ninguna encaja, devolvé "UNMAPPED".
- Salida en JSON VÁLIDO con el formato indicado.
- La cantidad ya está dada (no la cambies).
- Insensible a mayúsculas/minúsculas, tildes, plural/singular y género.
- Si no se especifica color y existe variante blanca, asumí blanca.
- TVs: tratá led/tv/televisor/smart como TV y respetá solo el tamaño (ignorá orientación).
- Si no hay coincidencia exacta, devolvé UNMAPPED y explicá por qué en "nota".
"""
    return f"""{reglas}

CATÁLOGO (lista cerrada):
{json.dumps(catalogo_list, ensure_ascii=False, indent=2)}

ENTRADA (items a clasificar):
{json.dumps(items_json, ensure_ascii=False)}

SALIDA (JSON VÁLIDO):
{{ "items": [{{ "line_id": 0, "cantidad": 0, "descripcion": "", "original": "", "categoria": "UNMAPPED", "nota": "" }}] }}
"""

def _call_model(prompt: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content

# ===================== REPORTES =====================
def build_reporte_agrupado(totales: Dict[str, int], catalogo_obj: Dict[str, Any]) -> str:
    grupos = catalogo_obj.get("grupos", {})
    usado = set()
    out = []

    out.append("=== REPORTE AGRUPADO ===")
    for nombre_grupo in ORDER:
        subcats = grupos.get(nombre_grupo, [])
        lines = []
        for sub in subcats:
            qty = totales.get(sub, 0)
            if qty >= 1:
                lines.append(f"{sub}: {qty}")
                usado.add(sub)
        if lines:
            out.append(f"\n{nombre_grupo}")
            out.extend(lines)

    otros = [c for c in catalogo_obj["categorias"] if c not in usado and totales.get(c, 0) >= 1]
    if otros:
        out.append("\nOTROS")
        for c in otros:
            out.append(f"{c}: {totales.get(c, 0)}")

    return "\n".join(out)

def build_unmapped(unmapped: List[Dict[str, Any]]) -> str:
    if not unmapped:
        return ""
    out = []
    out.append("\n=== UNMAPPED (revisar catálogo o descripciones) ===")
    for u in unmapped:
        qty = u.get("cantidad", 0)
        line_id = u.get("line_id", "")
        original = (u.get("original", "") or u.get("descripcion_original", "") or "").strip()
        motivo = (u.get("nota", "") or u.get("motivo_force", "") or "sin motivo provisto").strip()
        out.append(f"{qty} , {original}, L{line_id} -> {motivo}")
    return "\n".join(out)

# ===================== CORE =====================
def clasificar_y_sumar(raw_csv: str = "raw.csv",
                       catalog_path: str = "catalogo.json",
                       chunk_size: int = 150) -> str:
    # 1) Leer RAW
    rows = list(csv.DictReader(open(raw_csv, encoding="utf-8")))
    items_in = [{"line_id": int(r["line_id"]),
                 "cantidad": int(r["cantidad"]),
                 "descripcion_original": r["descripcion_original"]} for r in rows]
    suma_bruta = sum(i["cantidad"] for i in items_in)

    # 🔎 Debug: llamadas previstas
    n_llamadas = math.ceil(len(items_in) / chunk_size)
    print(f"[INFO] Total ítems={len(items_in)}, chunk_size={chunk_size}, llamadas previstas={n_llamadas}")

    # 2) Catálogo
    catalogo_obj = json.load(open(catalog_path, encoding="utf-8"))
    catalogo_categorias = catalogo_obj["categorias"]

    # 3) Preproceso + mapeo directo
    items_llm = []
    unmapped_forzados = []
    direct_totales = defaultdict(int)  # ← totales mapeados sin LLM

    for it in items_in:
        desc_norm, force_unmapped, motivo = normalizar_descripcion(it["descripcion_original"])

        if force_unmapped:
            unmapped_forzados.append({
                "line_id": it["line_id"],
                "cantidad": it["cantidad"],
                "original": it["descripcion_original"],
                "nota": "",
                "motivo_force": motivo
            })
            continue

        # Intento de mapeo directo a catálogo (insensible a caso/acentos)
        cat_direct = _find_cat_real(desc_norm, catalogo_categorias)
        if cat_direct:
            direct_totales[cat_direct] += it["cantidad"]
        else:
            # Si no se pudo mapear directo, lo mandamos al LLM
            items_llm.append({
                "line_id": it["line_id"],
                "cantidad": it["cantidad"],
                "descripcion": desc_norm,       # para clasificar
                "original": it["descripcion_original"]
            })

    # 4) Clasificar por lotes con LLM (solo lo no mapeado directo)
    resultados = []
    for i in range(0, len(items_llm), chunk_size):
        lote = items_llm[i:i+chunk_size]
        if not lote:
            continue
        prompt = _build_prompt(lote, catalogo_categorias)
        raw_resp = _call_model(prompt)
        data = json.loads(raw_resp)
        resultados.extend(data.get("items", []))

    # 5) Sumar (case + accent insensitive) lo que vino del LLM
    totales = defaultdict(int, direct_totales)  # arranco con los directos
    unmapped = []
    for it in resultados:
        cat = (it.get("categoria", "UNMAPPED") or "UNMAPPED").strip()
        qty = int(it.get("cantidad", 0))
        real = _find_cat_real(cat, catalogo_categorias)
        if not real:
            unmapped.append({
                "line_id": it.get("line_id", ""),
                "cantidad": qty,
                "original": it.get("original", it.get("descripcion", "")),
                "nota": it.get("nota", "sin motivo provisto")
            })
        else:
            totales[real] += qty

    # + forzados
    for u in unmapped_forzados:
        unmapped.append(u)

    # 6) Checksum
    suma_mapeada = sum(totales.values()) + sum(i["cantidad"] for i in unmapped)
    delta = suma_mapeada - suma_bruta
    print(f"[CHK] bruta={suma_bruta} mapeada={suma_mapeada} delta={delta}")

    # 7) Salida final
    reporte_agrupado = build_reporte_agrupado(totales, catalogo_obj)
    bloque_unmapped = build_unmapped(unmapped)

    salida_final = reporte_agrupado
    if bloque_unmapped:
        salida_final += "\n" + bloque_unmapped

    return salida_final

# ===================== CLI =====================
if __name__ == "__main__":
    print(clasificar_y_sumar())
