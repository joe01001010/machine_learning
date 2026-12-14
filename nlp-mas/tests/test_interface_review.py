import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from interface_review import apply_review, interface_sites


class InterfaceReviewTests(unittest.TestCase):
    def test_groups_nested_calls_and_multiline_user_type_definition(self):
        source = ('typedef int Value;\nValue f(Value);\nValue f(\nValue x) { return x; }\n'
                  'int main(void) { /* f(1) */ return f(f(2)); }\n')
        sites=interface_sites(source)['f']
        self.assertEqual([s[0] for s in sites],['declaration','definition','call','call'])
        self.assertEqual(sites[1][2:4],(3,4))
        self.assertEqual([s[1] for s in sites[2:]],['main','main'])

    def test_review_can_only_modify_identified_lines(self):
        self.assertEqual(apply_review('a\nb\n','LINE 2\nc\nEND',{2}),'a\nc\n')
        with self.assertRaises(ValueError):
            apply_review('a\nb\n','LINE 1\nc\nEND',{2})
