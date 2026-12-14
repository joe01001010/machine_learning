from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import Config, Experiment
from feature_trace import collect_trace


class TraceCollectionTests(unittest.TestCase):
    def test_replays_argv_and_stdin_and_traces_caught_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed=Path(tmp)/'src'
            seed.mkdir()
            src=("import sys\nfrom helper import choose\n"
                 "try:\n    print(choose(sys.argv[1], input()))\n"
                 "except LookupError:\n    print('fallback')\n")
            (seed/'app.py').write_text(src,encoding='utf-8')
            (seed/'helper.py').write_text("def choose(arg, word):\n    return {word:1}[arg]\n",encoding='utf-8')
            exp=Experiment(Config(prompt='Trace fixture',output=Path(tmp)/'out',entrypoint='app.py'))
            traced=collect_trace(exp,seed,dict(args=['miss'],stdin='input\n'))
            self.assertEqual(traced['stdout'].splitlines(),['fallback'])
            self.assertEqual(traced['return_code'],0)
            origin=next(r for r in traced['locations'] if r['event']=='exception' and r['file']=='helper.py')
            self.assertEqual((origin['function'],origin['line']),('choose',2))
            self.assertIn('KeyError',origin['detail'])
            self.assertIn("'input'",origin['detail'])
            self.assertEqual(set(p.name for p in seed.iterdir()),{'app.py','helper.py'})

    def test_success_output_mismatch_has_actual_computed_locals(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed=Path(tmp)/'src'
            seed.mkdir()
            (seed/'app.py').write_text("def show():\n    answer = 7\n    print(answer)\nshow()\n",encoding='utf-8')
            exp=Experiment(Config(prompt='Trace fixture',output=Path(tmp)/'out',entrypoint='app.py'))
            traced=collect_trace(exp,seed,dict(args=[],stdin=''))
            self.assertEqual(traced['stdout'].splitlines(),['7'])
            self.assertTrue(any(r['source']=='print(answer)' and 'answer=7' in r['detail'] for r in traced['locations']))
