import tempfile
import unittest
from pathlib import Path

from slr.config import Settings
from slr.index.hybrid_index import HybridIndex
from slr.ingestion.bibtex import load_bibtex, parse_bibtex
from slr.ingestion.csv_loader import load_csv
from slr.ingestion.doi import extract_doi, fetch_crossref
from slr.ingestion.pdf_loader import load_pages
from slr.ingestion.pipeline import IngestionPipeline
from slr.models import Paper
from slr.net import NetworkError
from slr.security import EmptyDocumentError, InvalidDocumentError

from .helpers import HAS_PYPDF, SAMPLE, make_pdf


def fresh_pipeline(**kw):
    s = Settings(db_path=":memory:", **kw)
    return IngestionPipeline(HybridIndex(s), s)


class TestPdfImport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    @unittest.skipUnless(HAS_PYPDF, "pypdf requis")
    def test_real_pdf_import_keeps_pages(self):
        f = self.dir / "demo.pdf"
        f.write_bytes(make_pdf(["Abstract\nWe test PDF import with accuracy 91.2% on CIFAR-100.", "Results\nSecond page content about transformers."]))
        pages = load_pages(f)
        self.assertEqual(len(pages), 2)
        self.assertIn("91.2%", pages[0])
        pipe = fresh_pipeline()
        rep = pipe.ingest_file(f)
        self.assertEqual(rep.papers_added, 1)
        pages_in_index = {c.page for c in pipe.index.chunks.values()}
        self.assertEqual(pages_in_index, {1, 2})

    def test_corrupted_pdf_is_rejected_cleanly(self):
        f = self.dir / "broken.pdf"
        f.write_bytes(b"this is definitely not a pdf")
        with self.assertRaises(InvalidDocumentError):
            load_pages(f)
        rep = fresh_pipeline().ingest_file(f)                 # ne plante pas : fichier ignoré + raison
        self.assertEqual(rep.papers_added, 0)
        self.assertIn("PDF", rep.skipped[0]["reason"])

    @unittest.skipUnless(HAS_PYPDF, "pypdf requis")
    def test_truncated_pdf_is_rejected(self):
        f = self.dir / "trunc.pdf"
        f.write_bytes(make_pdf(["Hello world"])[:120])
        rep = fresh_pipeline().ingest_file(f)
        self.assertEqual(rep.papers_added, 0)
        self.assertTrue(rep.skipped)

    def test_oversized_file_is_rejected(self):
        f = self.dir / "big.txt"
        f.write_text("x" * 2_000_000)
        with self.assertRaises(InvalidDocumentError):
            load_pages(f, Settings(max_pdf_mb=1))

    def test_missing_empty_and_unsupported_files(self):
        with self.assertRaises(InvalidDocumentError):
            load_pages(self.dir / "nope.pdf")
        empty = self.dir / "empty.txt"
        empty.write_text("")
        with self.assertRaises(InvalidDocumentError):
            load_pages(empty)
        blank = self.dir / "blank.txt"
        blank.write_text("   \n\f  \n")
        with self.assertRaises(EmptyDocumentError):
            load_pages(blank)
        exe = self.dir / "x.exe"
        exe.write_bytes(b"MZ")
        with self.assertRaises(InvalidDocumentError):
            load_pages(exe)

    def test_empty_document_adds_nothing(self):
        blank = self.dir / "blank.txt"
        blank.write_text("\n\f\n")
        pipe = fresh_pipeline()
        rep = pipe.ingest_file(blank)
        self.assertEqual((rep.papers_added, rep.chunks_added), (0, 0))
        self.assertEqual(len(pipe.index.chunks), 0)

    def test_repeated_headers_and_page_numbers_removed(self):
        bodies = ["Alpha models converge quickly.", "Beta networks need regularization.", "Gamma layers improve recall.", "Delta heads reduce latency."]
        pages = [f"Journal of Tests 2024\n## Results\n{b}\n{i + 1}" if i == 0 else f"Journal of Tests 2024\n{b}\n{i + 1}" for i, b in enumerate(bodies)]
        f = self.dir / "hdr.txt"
        f.write_text("\f".join(pages))
        cleaned = load_pages(f)
        self.assertTrue(all("Journal of Tests" not in p for p in cleaned))
        self.assertTrue(all(not p.strip().endswith(str(i + 1)) for i, p in enumerate(cleaned)))
        self.assertIn("Alpha models", cleaned[0])

    def test_multiple_files_at_once_with_bibtex_and_csv(self):
        pipe = fresh_pipeline()
        files = sorted(SAMPLE.glob("paper_*.txt"))
        rep = pipe.ingest_many(files, bib=SAMPLE / "papers.bib")
        self.assertEqual(rep.papers_added, 8)
        paper = pipe.index.papers["paper_b"]
        self.assertEqual(paper.year, 2023)
        self.assertEqual(paper.doi, "10.9999/demo.002")
        self.assertIn("Okafor", paper.authors[0])
        chunk = next(c for c in pipe.index.chunks.values() if c.paper_id == "paper_b")
        for key in ("paper_id", "title", "authors", "year", "page", "section", "text", "doi"):
            self.assertTrue(getattr(chunk, key) not in (None, "", []), key)
        # CSV : mêmes métadonnées, autre format
        pipe2 = fresh_pipeline()
        pipe2.ingest_many(files, csv_path=SAMPLE / "papers.csv")
        self.assertEqual(pipe2.index.papers["paper_g"].study_type, "benchmark")

    def test_reingestion_is_idempotent(self):
        pipe = fresh_pipeline()
        f = SAMPLE / "paper_a.txt"
        r1 = pipe.ingest_file(f)
        r2 = pipe.ingest_file(f)
        self.assertGreater(r1.chunks_added, 0)
        self.assertEqual(r2.chunks_added, 0)


class TestBibtexCsvDoi(unittest.TestCase):
    def test_bibtex_nested_braces_quotes_and_authors(self):
        txt = '''@article{k1, title = {A {Deep} Study of {CNN}s}, author = "Doe, Jane and Roe, Rick", year = 2021, doi = {10.1/x}}
        @inproceedings{k2, title={Second}, author={A. B. Cde}, year={2020}}'''
        entries = parse_bibtex(txt)
        self.assertEqual([e["_key"] for e in entries], ["k1", "k2"])
        self.assertEqual(entries[0]["title"], "A Deep Study of CNNs")
        from slr.ingestion.bibtex import entries_to_papers
        p = entries_to_papers(entries)[0]
        self.assertEqual(p.authors, ["Jane Doe", "Rick Roe"])
        self.assertEqual(p.year, 2021)

    def test_load_bibtex_file_and_csv_file(self):
        self.assertEqual(len(load_bibtex(SAMPLE / "papers.bib")), 8)
        rows = load_csv(SAMPLE / "papers.csv")
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows[0].paper_id, "paper_a")

    def test_extract_doi(self):
        self.assertEqual(extract_doi("https://doi.org/10.1234/ABC.def-1."), "10.1234/abc.def-1")
        self.assertIsNone(extract_doi("pas de doi ici"))

    def test_crossref_metadata_with_fake_fetch(self):
        fake = lambda url, timeout: {"message": {"title": ["T"], "author": [{"given": "A", "family": "B"}],
                                                 "issued": {"date-parts": [[2020]]}, "abstract": "<jats:p>Hello <b>world</b></jats:p>"}}
        p = fetch_crossref("10.1/x", fetch_json=fake)
        self.assertEqual((p.title, p.year, p.abstract), ("T", 2020, "Hello world"))
        self.assertEqual(p.authors, ["A B"])


class TestUrlIngestion(unittest.TestCase):
    def test_doi_ingestion_indexes_abstract(self):
        s = Settings(db_path=":memory:")
        crossref = lambda doi, mailto="", timeout=0: Paper("doi_1", "Fake paper", ["X Y"], 2024, doi, "A short abstract about models.", "crossref")
        pipe = IngestionPipeline(HybridIndex(s), s, crossref=crossref)
        rep = pipe.ingest_doi_or_url("10.1234/fake")
        self.assertEqual(rep.papers_added, 1)
        self.assertEqual(pipe.index.chunks_of("doi_1")[0].section, "Abstract")

    def test_network_failure_is_reported_not_raised(self):
        s = Settings(db_path=":memory:")

        def boom(*a, **k):
            raise NetworkError("hors ligne")
        pipe = IngestionPipeline(HybridIndex(s), s, fetcher=boom)
        rep = pipe.ingest_doi_or_url("https://example.org/paper")
        self.assertEqual(rep.papers_added, 0)
        self.assertIn("hors ligne", rep.skipped[0]["reason"])

    def test_html_url_with_fake_fetcher(self):
        s = Settings(db_path=":memory:")
        fetch = lambda url, timeout=0, max_bytes=0: (b"<html><script>x()</script><p>Transformers reach 95% accuracy.</p></html>", "text/html")
        pipe = IngestionPipeline(HybridIndex(s), s, fetcher=fetch)
        rep = pipe.ingest_doi_or_url("https://example.org/page")
        self.assertEqual(rep.papers_added, 1)
        self.assertNotIn("x()", next(iter(pipe.index.chunks.values())).text)

    @unittest.skipUnless(HAS_PYPDF, "pypdf requis")
    def test_pdf_url_with_fake_fetcher(self):
        s = Settings(db_path=":memory:")
        data = make_pdf(["Abstract\nPDF downloaded from a link with accuracy 90.0%."])
        pipe = IngestionPipeline(HybridIndex(s), s, fetcher=lambda url, timeout=0, max_bytes=0: (data, "application/pdf"))
        rep = pipe.ingest_doi_or_url("https://example.org/paper.pdf")
        self.assertEqual(rep.papers_added, 1)


if __name__ == "__main__":
    unittest.main()
