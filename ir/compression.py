class GapCompressor:
    """
    Implements Gap Encoding compression for inverted index.

    Example:
      [3, 10, 15] -> [3, 7, 5]

    Note: docIDs must be sortable numeric or convertible.
    If your docIDs are filenames, we map them to numeric IDs in engine.py.
    """

    @staticmethod
    def compress(postings: list[int]) -> list[int]:
        if not postings:
            return []

        compressed = [postings[0]]
        for i in range(1, len(postings)):
            compressed.append(postings[i] - postings[i - 1])

        return compressed

    @staticmethod
    def decompress(gaps: list[int]) -> list[int]:
        if not gaps:
            return []

        postings = [gaps[0]]
        for i in range(1, len(gaps)):
            postings.append(postings[-1] + gaps[i])

        return postings
