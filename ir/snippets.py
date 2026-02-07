import re
import html


class SnippetGenerator:
    """
    Generates preview snippets and performs safe highlighting for HTML rendering.
    """

    def __init__(self, snippet_length: int = 200):
        self.snippet_length = snippet_length

    def generate_snippet(self, content: str, query_terms: list[str]) -> str:
        """
        Extracts a snippet around the first occurrence of any query term.
        If no match exists, returns the beginning of the document.
        """

        if not content:
            return ""

        lowered = content.lower()

        first_pos = None
        for term in query_terms:
            term = term.strip().lower()
            if not term:
                continue

            pos = lowered.find(term)
            if pos != -1 and (first_pos is None or pos < first_pos):
                first_pos = pos

        if first_pos is None:
            snippet = content[: self.snippet_length].strip()
            return snippet + "..." if len(content) > self.snippet_length else snippet

        start = max(0, first_pos - self.snippet_length // 2)
        end = min(len(content), first_pos + self.snippet_length // 2)

        snippet = content[start:end].strip()

        if start > 0:
            snippet = "..." + snippet
        if end < len(content):
            snippet = snippet + "..."

        return snippet

    def count_matches(self, content: str, query_terms: list[str]) -> int:
        """
        Counts total matches of query terms in the document (whole-word match).
        """

        if not content:
            return 0

        text = content.lower()
        total = 0

        for term in set(query_terms):
            term = term.strip().lower()
            if not term:
                continue

            # Whole word match
            pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
            total += len(pattern.findall(text))

        return total

    def highlight_terms_html(self, text: str, query_terms: list[str]) -> str:
        """
        Safely highlights terms inside a text for HTML output.
        Uses escaping first, then highlights.
        """

        if not text:
            return ""

        # Escape HTML first (prevents XSS injection)
        safe_text = html.escape(text)

        # Sort longer terms first to prevent partial replacements
        sorted_terms = sorted(set(query_terms), key=len, reverse=True)

        for term in sorted_terms:
            term = term.strip()
            if not term:
                continue

            # Replace whole words (case-insensitive)
            pattern = re.compile(rf"(\b{re.escape(term)}\b)", re.IGNORECASE)
            safe_text = pattern.sub(r"<mark>\1</mark>", safe_text)

        return safe_text

    def document_stats(self, content: str) -> dict:
        """
        Returns basic document stats useful for UI display.
        """

        if not content:
            return {"characters": 0, "words": 0, "lines": 0}

        words = re.findall(r"[a-zA-Z]+", content)
        lines = content.splitlines()

        return {
            "characters": len(content),
            "words": len(words),
            "lines": len(lines)
        }
