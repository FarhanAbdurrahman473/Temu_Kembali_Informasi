"""Prapemrosesan koleksi dokumen hasil crawling untuk sistem temu kembali."""

from __future__ import annotations

import argparse
import html
import re
import unicodedata
from pathlib import Path

import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = BASE_DIR / "data" / "dataset_crawling_ir.csv"
DEFAULT_OUTPUT = BASE_DIR / "data" / "dataset_preprocessed.csv"

BOILERPLATE_PATTERNS = [
    r"Dilarang keras mengambil konten.*?Kantor Berita ANTARA\.?",
    r"Baca selengkapnya di sini\.?",
    r"Baca juga\s*:.*?(?=(?:\s+[A-Z][a-z]+\s*\(ANTARA\))|$)",
    r"COPYRIGHT\s*\(C\)\s*\d{4}.*$",
    r"Editor\s*:.*$",
    r"Pewarta\s*:.*$",
    r"Foto\s*:.*$",
    r"Ilustrasi\s*:.*$",
    r"\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*\s*\(ANTARA\)\s*[-–—]?\s*",
    r"\(ANTARA(?:/[A-Za-z]+)?\)\s*[-–—]?\s*",
]

EXTRA_STOPWORDS = {
    "antara",
    "jakarta",
    "jakbar",
    "jaktim",
    "jakpus",
    "jakut",
    "jabar",
    "jateng",
    "jatim",
    "jawa",
    "barat",
    "timur",
    "pusat",
    "utara",
    "selatan",
    "kota",
    "kabupaten",
    "baca",
    "selengkapnya",
    "sini",
    "dilarang",
    "keras",
    "mengambil",
    "konten",
    "crawling",
    "pengindeksan",
    "otomatis",
    "situs",
    "web",
    "izin",
    "tertulis",
    "kantor",
    "berita",
    "copyright",
    "editor",
    "pewarta",
    "foto",
    "ilustrasi",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HTML_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z]+")
_SPACE_RE = re.compile(r"\s+")
_NUMBER_RANGE_RE = re.compile(r"(?<=\d)\?(?=\d)")

CONTENT_KEEP = {
    "ibu",
    "orang",
}

STEM_OVERRIDES = {
    "perampokan": "rampok",
    "penculikan": "culik",
    "penculik": "culik",
}

_stemmer = StemmerFactory().create_stemmer()
_stopwords = (set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS) - CONTENT_KEEP
_stem_cache: dict[str, str] = {}


def strip_boilerplate(text: str) -> str:
    cleaned = text
    for pattern in BOILERPLATE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE | re.DOTALL)
    return cleaned


def normalize_text(text: str) -> str:
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
        "\u2026": "...",
        "\ufffd": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    text = _NUMBER_RANGE_RE.sub("-", text)
    text = text.replace('""', '"')
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    return text


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    return _TOKEN_RE.findall(text)


def stem_token(token: str) -> str:
    cached = _stem_cache.get(token)
    if cached is not None:
        return cached
    stemmed = STEM_OVERRIDES.get(token, _stemmer.stem(token))
    _stem_cache[token] = stemmed
    return stemmed


def preprocess_text(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        return []
    cleaned = strip_boilerplate(text)
    cleaned = normalize_text(cleaned)
    tokens = [tok for tok in tokenize(cleaned) if len(tok) > 1]
    tokens = [tok for tok in tokens if tok not in _stopwords]
    tokens = [stem_token(tok) for tok in tokens]
    return [tok for tok in tokens if tok and tok not in _stopwords]


def preprocess_query(query: str) -> list[str]:
    return preprocess_text(query)


def clean_document_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = strip_boilerplate(text)
    cleaned = normalize_text(cleaned)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def load_dataset(path: Path = DEFAULT_INPUT) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    required = {"doc_id", "title", "url", "content", "crawl_date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing)}")
    return df


def preprocess_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    original_rows = len(df)
    df = df.copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["content"] = df["content"].fillna("").astype(str)

    empty_before = int((df["content"].str.strip() == "").sum())
    df = df[df["content"].str.strip() != ""]

    df["_content_hash"] = df["content"].str.strip().str.lower()
    duplicates_url = int(df.duplicated(subset=["url"]).sum())
    duplicates_title = int(df.duplicated(subset=["title"]).sum())
    duplicates_content = int(df.duplicated(subset=["_content_hash"]).sum())
    df = df.drop_duplicates(subset=["url"])
    df = df.drop_duplicates(subset=["title"])
    df = df.drop_duplicates(subset=["_content_hash"])

    df["content_clean"] = df["content"].map(clean_document_text)
    original_tokens = df["content_clean"].map(tokenize)
    df["tokens"] = df["content_clean"].map(preprocess_text)
    df["token_count"] = df["tokens"].map(len)
    df["raw_token_count"] = original_tokens.map(len)

    empty_after = int((df["token_count"] == 0).sum())
    df = df[df["token_count"] > 0].copy()
    df["tokens_text"] = df["tokens"].map(lambda tokens: " ".join(tokens))
    df = df.drop(columns=["_content_hash"])

    stats = {
        "baris_awal": original_rows,
        "nilai_kosong": empty_before,
        "duplikat_url": duplicates_url,
        "duplikat_judul": duplicates_title,
        "duplikat_isi": duplicates_content,
        "dokumen_setelah_prapemrosesan": len(df),
        "dokumen_token_kosong": empty_after,
        "rata_rata_token_mentah": round(float(df["raw_token_count"].mean()), 2),
        "rata_rata_token_bersih": round(float(df["token_count"].mean()), 2),
        "stopword": len(_stopwords),
        "ukuran_cache_stemming": len(_stem_cache),
    }
    return df, stats


def save_dataset(df: pd.DataFrame, path: Path = DEFAULT_OUTPUT) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "doc_id",
        "title",
        "url",
        "content_clean",
        "tokens_text",
        "token_count",
        "crawl_date",
        "published_date",
    ]
    columns = [col for col in columns if col in df.columns]
    df[columns].to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prapemrosesan dataset Tugas 2 IR")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dataframe = load_dataset(args.input)
    processed, stats = preprocess_dataset(dataframe)
    save_dataset(processed, args.output)

    print("Statistik prapemrosesan:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print(f"\nDataset tersimpan di: {args.output}")

    sample = processed.iloc[0]
    print("\nContoh sebelum/sesudah (D1):")
    print("SEBELUM :", dataframe.iloc[0]["content"][:300].replace("\n", " "))
    print("SESUDAH :", sample["content_clean"][:300])
    print("TOKEN   :", " ".join(sample["tokens"][:40]))


if __name__ == "__main__":
    main()
