"""Construye diccionarios limpios sin basura de Scrabble + mapa de frecuencias + bigramas ponderados.

Salida en app/datos/:
  - es.txt         (palabras reales en español, sin tildes, preserva ñ; 1-letra solo a/e/o/u/y)
  - en.txt         (palabras reales de frecuencia verificada en inglés; 1-letra solo a/i; cero 'kv/tng/wrnt')
  - freq.json      (bonus de log-frecuencia [0.0..2.2] para palabras comunes de ES y EN)
  - bigrams.json   (log P(c2 | c1) ponderado por frecuencia real de uso en ES y EN)
"""
import json
import math
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = APP_DIR / "datos"
OUT_MODEL_DIR = APP_DIR / "modelo"

VALID_ES = re.compile(r"^[a-zñ]+$")
VALID_EN = re.compile(r"^[a-z]+$")
HAS_VOWEL_ES = re.compile(r"[aeiouy]")
HAS_VOWEL_EN = re.compile(r"[aeiouy]")

VALID_ES_1 = {"a", "e", "o", "u", "y"}
VALID_ES_2 = {
    "al", "da", "de", "di", "do", "el", "en", "es", "ex", "fa", "fe", "ha", "he",
    "ir", "la", "le", "lo", "me", "mi", "ni", "no", "oh", "os", "re", "se", "si",
    "so", "su", "te", "ti", "tu", "un", "va", "ve", "vi", "ya", "yo",
}

VALID_EN_1 = {"a", "i"}
VALID_EN_2 = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is",
    "it", "me", "my", "no", "of", "oh", "ok", "on", "or", "so", "to", "up", "us", "we",
}


def normalize_es(word: str) -> str:
    w = word.strip().lower().replace("ñ", "\x01")
    w = unicodedata.normalize("NFD", w)
    w = "".join(ch for ch in w if unicodedata.category(ch) != "Mn")
    return w.replace("\x01", "ñ")


def load_freq_file(path: Path, is_es: bool) -> dict[str, int]:
    freqs: dict[str, int] = defaultdict(int)
    valid_re = VALID_ES if is_es else VALID_EN
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        raw_w, raw_c = parts[0], parts[1]
        try:
            cnt = int(raw_c)
        except ValueError:
            continue
        w = normalize_es(raw_w) if is_es else raw_w.lower()
        if not valid_re.match(w):
            continue
        freqs[w] += cnt
    return dict(freqs)


def compute_weighted_log_bigrams(freq_map: dict[str, int], alphabet: str) -> dict[str, dict[str, float]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    totals: Counter = Counter()

    for w, cnt in freq_map.items():
        if len(w) < 2:
            continue
        # Peso logarítmico suavizado para que "de/el/que" no aplasten totalmente otros bigramas válidos
        weight = math.log1p(cnt)
        padded = "^" + w + "$"
        for a, b in zip(padded[:-1], padded[1:]):
            counts[a][b] += weight
            totals[a] += weight

    targets = list(alphabet) + ["$"]
    vocab_n = len(targets)
    table: dict[str, dict[str, float]] = {}
    for a in ["^"] + list(alphabet):
        tot = totals[a] + vocab_n
        row = {}
        for b in targets:
            prob = (counts[a][b] + 1.0) / tot
            row[b] = round(math.log(prob), 4)
        table[a] = row
    return table


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    es_50k = load_freq_file(DATA_DIR / "es_50k.txt", is_es=True)
    en_50k = load_freq_file(DATA_DIR / "en_50k.txt", is_es=False)

    # 1. Español limpio: conservar formas flexionadas válidas (>=3 letras con vocal) de es.txt + es_50k
    es_clean = set(VALID_ES_1) | set(VALID_ES_2)
    es_prev = DATA_DIR / "es.txt"
    if es_prev.exists():
        for line in es_prev.read_text(encoding="utf-8", errors="ignore").splitlines():
            w = normalize_es(line)
            if len(w) >= 3 and len(w) <= 26 and VALID_ES.match(w) and HAS_VOWEL_ES.search(w):
                es_clean.add(w)
    for w, cnt in es_50k.items():
        if len(w) >= 3 and len(w) <= 26 and cnt >= 5 and HAS_VOWEL_ES.search(w):
            es_clean.add(w)

    # 2. Inglés limpio: SOLO palabras verificadas por frecuencia real (en_50k, cnt >= 25), sin basura Scrabble
    en_clean = set(VALID_EN_1) | set(VALID_EN_2)
    for w, cnt in en_50k.items():
        if len(w) == 3 and cnt >= 250 and HAS_VOWEL_EN.search(w):
            en_clean.add(w)
        elif len(w) >= 4 and len(w) <= 24 and cnt >= 30 and HAS_VOWEL_EN.search(w):
            en_clean.add(w)

    # 3. Bonus de frecuencia compacto (top 20k ES y top 15k EN) escalado a [0.15 .. 2.20]
    def build_freq_bonus(freq_map: dict[str, int], valid_set: set[str], limit: int) -> dict[str, float]:
        items = [(w, c) for w, c in freq_map.items() if w in valid_set and c >= 10]
        items.sort(key=lambda kv: -kv[1])
        items = items[:limit]
        if not items:
            return {}
        max_log = math.log1p(items[0][1])
        min_log = math.log1p(items[-1][1])
        span = max(1e-6, max_log - min_log)
        out = {}
        for w, c in items:
            norm = (math.log1p(c) - min_log) / span  # 0..1
            out[w] = round(0.15 + norm * 2.05, 3)
        return out

    freq_bonus = {
        "es": build_freq_bonus(es_50k, es_clean, 20000),
        "en": build_freq_bonus(en_50k, en_clean, 12000),
    }

    (DATA_DIR / "es.txt").write_text("\n".join(sorted(es_clean)), encoding="utf-8")
    (DATA_DIR / "en.txt").write_text("\n".join(sorted(en_clean)), encoding="utf-8")
    (DATA_DIR / "freq.json").write_text(json.dumps(freq_bonus, ensure_ascii=False), encoding="utf-8")

    # 4. Bigramas ponderados por frecuencia real
    bigrams = {
        "es": compute_weighted_log_bigrams({w: c for w, c in es_50k.items() if w in es_clean}, "abcdefghijklmnñopqrstuvwxyz"),
        "en": compute_weighted_log_bigrams({w: c for w, c in en_50k.items() if w in en_clean}, "abcdefghijklmnopqrstuvwxyz"),
        "defaultPenalty": -9.5,
    }
    (DATA_DIR / "bigrams.json").write_text(json.dumps(bigrams, ensure_ascii=False), encoding="utf-8")

    # Limpiar archivos raw temporales es_50k.txt y en_50k.txt
    for tmp in ("es_50k.txt", "en_50k.txt"):
        p = DATA_DIR / tmp
        if p.exists():
            p.unlink()

    if (ROOT / "modelo" / "handware.onnx").exists():
        shutil.copy2(ROOT / "modelo" / "handware.onnx", OUT_MODEL_DIR / "handware.onnx")
    if (ROOT / "modelo" / "prototypes.json").exists():
        shutil.copy2(ROOT / "modelo" / "prototypes.json", OUT_MODEL_DIR / "prototypes.json")

    print(f"ES limpio: {len(es_clean)} palabras ({(DATA_DIR/'es.txt').stat().st_size/1024:.0f} KB)")
    print(f"EN limpio: {len(en_clean)} palabras ({(DATA_DIR/'en.txt').stat().st_size/1024:.0f} KB)")
    print(f"Freq bonus: {len(freq_bonus['es'])} ES / {len(freq_bonus['en'])} EN ({(DATA_DIR/'freq.json').stat().st_size/1024:.0f} KB)")
    print(f"Check basura EN: kv={'kv' in en_clean}, wrnt={'wrnt' in en_clean}, tng={'tng' in en_clean}, s={'s' in en_clean}")
    print(f"Check válidas ES: a={'a' in es_clean}, y={'y' in es_clean}, fumar={'fumar' in es_clean}, mejores={'mejores' in es_clean}, amigos={'amigos' in es_clean}")


if __name__ == "__main__":
    main()
