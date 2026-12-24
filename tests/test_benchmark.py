import unittest
from run_benchmark import sample_ids, summarize, percentile, read_aligned_text

class BenchmarkTests(unittest.TestCase):
    def test_line_alignment_preserves_blank_lines(self):
        self.assertEqual(read_aligned_text(b"first\n\nthird\n"), {"1":"first","2":"","3":"third"})

    def test_pairs_and_missing(self):
        corpora = {"en":{"1":"A","2":"B","3":"C"},"de":{"1":"X","2":"","4":"Z"}}
        self.assertEqual(sample_ids(corpora,100),(["1"],1))

    def test_reproducible_sampling(self):
        corpora = {"en":{str(i):"a" for i in range(20)},"de":{str(i):"b" for i in range(20)}}
        self.assertEqual(sample_ids(corpora,10),sample_ids(corpora,10))
        self.assertEqual(len(sample_ids(corpora,10)[0]),10)

    def test_ratio_is_ratio_of_totals(self):
        data = [{"tokenizer":"test","language":l,"tokens":n} for l,n in
                [("English",10),("English",20),("German",15),("German",30)]]
        values = {r["language"]:r for r in summarize(data)}
        self.assertEqual(values["English"]["token_ratio"],1.0)
        self.assertEqual(values["German"]["token_ratio"],1.5)
        self.assertEqual(values["German"]["token_premium_pct"],50)

    def test_percentile(self):
        self.assertAlmostEqual(percentile([1,2,3,4,5],.9),4.6)

    def test_unbalanced(self):
        with self.assertRaises(ValueError):
            summarize([{"tokenizer":"t","language":"English","tokens":1},
                       {"tokenizer":"t","language":"German","tokens":1},
                       {"tokenizer":"t","language":"German","tokens":2}])

if __name__=="__main__":
    unittest.main()
