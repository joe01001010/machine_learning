import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from source_repair import anchored_source, locate_quote


class QuotedSourceEdits(unittest.TestCase):
    source = ('int first(void) {\n    return 1;\n}\n'
              'int second(void) {\n    return 1;\n}\n')

    def propose(self, edits):
        run = SimpleNamespace(config=SimpleNamespace(prompt='Return the requested integer.'))
        answer = 'Different return value required.\n' + '\n'.join(
            f"SECTION {edit['section']}\n<<<<<<< SEARCH\n{edit['old']}\n=======\n{edit['new']}\n>>>>>>> REPLACE"
            for edit in edits)
        with patch('source_repair.closest_failure', return_value={'case':'T1'}), \
             patch('source_repair.chat', return_value=answer):
            return anchored_source(run, self.source, {}, [], 1, 0, '')

    def test_replacement_is_scoped_to_selected_function(self):
        result, plan = self.propose([{'section':'second','old':'return 1;','new':'    return 2;'}])
        self.assertEqual(result.decode(), self.source.replace('second(void) {\n    return 1',
                                                               'second(void) {\n    return 2'))
        self.assertEqual(plan['feedback_cases'], ['T1'])

    def test_unmatched_or_overlapping_edits_are_rejected(self):
        edit = {'section':'first','old':'return 1;','new':'return 2;'}
        for edits in ([{**edit,'old':'return 8;'}], [edit, edit]):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                self.propose(edits)

    def test_anchor_uses_the_same_visible_lines_as_the_prompt(self):
        source = 'int a = 1; // initialization\n\n /* old comment */\nreturn a;\n'
        self.assertEqual(locate_quote(source, 0, len(source), 'int a = 1;\nreturn a;'),
                         (0, len(source)))
