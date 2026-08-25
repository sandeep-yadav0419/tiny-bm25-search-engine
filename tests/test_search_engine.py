import unittest

from search_engine import BM25Index, Document


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.index = BM25Index()
        self.index.build([
            Document("1", "Python API", "Build reliable backend services with FastAPI and SQL"),
            Document("2", "React UI", "Create accessible frontend dashboards and charts"),
            Document("3", "Search systems", "Inverted indexes ranking BM25 and query processing"),
        ])

    def test_relevant_document_ranks_first(self):
        hits = self.index.search("BM25 search ranking")
        self.assertEqual(hits[0].document_id, "3")
        self.assertIn("bm25", hits[0].matched_terms)

    def test_no_matching_terms_returns_empty_list(self):
        self.assertEqual(self.index.search("kubernetes"), [])

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            self.index.build([Document("1", "A", "x"), Document("1", "B", "y")])


if __name__ == "__main__":
    unittest.main()
