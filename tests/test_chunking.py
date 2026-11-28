import unittest

from slr.config import Settings
from slr.ingestion.chunking import chunk_paper, chunk_text, heading_of, split_sections
from slr.models import Paper


class TestChunking(unittest.TestCase):
    def test_chunks_respect_size_and_overlap(self):
        text = " ".join(f"Sentence number {i} has exactly six words." for i in range(12))
        chunks = chunk_text(text, size=20, overlap=8)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(len(c.split()) <= 20 for c in chunks))
        # chevauchement : la dernière phrase d'un chunk ouvre le suivant
        last_sentence = chunks[0].rsplit(". ", 1)[-1].strip().rstrip(".")
        self.assertIn(last_sentence, chunks[1])

    def test_giant_sentence_is_hard_split(self):
        chunks = chunk_text(" ".join(["word"] * 95) + ".", size=40, overlap=5)
        self.assertTrue(all(len(c.split()) <= 40 for c in chunks))

    def test_headings(self):
        self.assertEqual(heading_of("## Results"), "Results")
        self.assertEqual(heading_of("1. Introduction"), "Introduction")
        self.assertEqual(heading_of("METHODS"), "Methodology")
        self.assertIsNone(heading_of("This is a normal sentence about results."))

    def test_section_carried_across_pages_and_metadata(self):
        paper = Paper("p1", "My Title", ["A B"], 2024, "10.1/x", source="upload", study_type="empirical")
        pages = ["## Methodology\nWe train a model for ten epochs.", "It continues on the next page with more detail."]
        chunks, _ = chunk_paper(paper, pages, Settings())
        self.assertEqual([c.page for c in chunks], [1, 2])
        self.assertEqual(chunks[1].section, "Methodology")
        self.assertEqual(chunks[0].chunk_id, "p1_p1_c0")
        self.assertEqual((chunks[0].doi, chunks[0].year, chunks[0].authors), ("10.1/x", 2024, ["A B"]))

    def test_references_are_dropped(self):
        paper = Paper("p1", "T")
        chunks, _ = chunk_paper(paper, ["## Results\nGood results here.\n## References\n[1] Someone. Some title. 2020."], Settings())
        self.assertTrue(all(c.section != "References" for c in chunks))
        self.assertEqual(len(chunks), 1)

    def test_split_sections_returns_current(self):
        segs, cur = split_sections("## Results\nA.\n## Limitations\nB.", "")
        self.assertEqual([s for s, _ in segs], ["Results", "Limitations"])
        self.assertEqual(cur, "Limitations")


if __name__ == "__main__":
    unittest.main()
