"""Boolean retrieval sederhana dengan dukungan AND, OR, NOT, dan tanda kurung."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .indexing import DEFAULT_INDEX, load_index
from .preprocessing import preprocess_query

_OPERATORS = {"AND", "OR", "NOT"}
_TOKEN_RE = re.compile(r"\(|\)|[^\s()]+")


class BooleanQueryError(ValueError):
    pass


def _posting_docs(index: dict, term: str) -> set[str]:
    entry = index["index"].get(term)
    if entry is None:
        return set()
    return set(entry["postings"].keys())


def _all_docs(index: dict) -> set[str]:
    return set(index["documents"].keys())


def _tokenize_expression(expression: str) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(expression):
        if raw in ("(", ")"):
            tokens.append(raw)
            continue
        upper = raw.upper()
        if upper in _OPERATORS:
            tokens.append(upper)
        else:
            processed = preprocess_query(raw)
            if processed:
                tokens.append(processed[0])
    return tokens


class _Parser:
    def __init__(self, tokens: list[str], index: dict):
        self.tokens = tokens
        self.index = index
        self.position = 0

    def _peek(self) -> str | None:
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def _consume(self) -> str:
        token = self._peek()
        if token is None:
            raise BooleanQueryError("Ekspresi boolean tidak lengkap")
        self.position += 1
        return token

    def parse(self) -> set[str]:
        result = self._parse_or()
        if self._peek() is not None:
            raise BooleanQueryError(f"Token tidak dikenali: {self._peek()}")
        return result

    def _parse_or(self) -> set[str]:
        result = self._parse_and()
        while self._peek() == "OR":
            self._consume()
            result |= self._parse_and()
        return result

    def _parse_and(self) -> set[str]:
        result = self._parse_not()
        while self._peek() == "AND":
            self._consume()
            result &= self._parse_not()
        return result

    def _parse_not(self) -> set[str]:
        if self._peek() == "NOT":
            self._consume()
            return _all_docs(self.index) - self._parse_not()
        return self._parse_primary()

    def _parse_primary(self) -> set[str]:
        token = self._peek()
        if token is None:
            raise BooleanQueryError("Ekspresi boolean tidak lengkap")
        if token == "(":
            self._consume()
            result = self._parse_or()
            if self._peek() != ")":
                raise BooleanQueryError("Tanda kurung tutup tidak ditemukan")
            self._consume()
            return result
        if token in _OPERATORS or token == ")":
            raise BooleanQueryError(f"Operator tidak valid pada posisi ini: {token}")
        self._consume()
        return _posting_docs(self.index, token)


def boolean_search(index: dict, expression: str) -> list[str]:
    tokens = _tokenize_expression(expression)
    if not tokens:
        return []
    return sorted(_Parser(tokens, index).parse(), key=lambda doc_id: int(doc_id[1:]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Boolean retrieval sederhana")
    parser.add_argument("query", help="Contoh: narkoba AND polisi")
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()

    index = load_index(args.index)
    docs = boolean_search(index, args.query)
    if not docs:
        print("Tidak ada dokumen yang cocok.")
        return
    print(f"Ditemukan {len(docs)} dokumen: {', '.join(docs)}")
    for doc_id in docs:
        document = index["documents"][doc_id]
        print(f"  {doc_id}: {document['title']}")
        print(f"        {document['url']}")


if __name__ == "__main__":
    main()
