"""Protocol/cache unit tests ONLY; the fake backend is never an experiment model.

Real Qwen evaluation is separately exercised by `main.py --smoke --stage all`.
These tests do not download or load an LLM and do not produce report metrics.
"""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from assignment.llm import (
    ANSWER_SYSTEM, CANDIDATE_SYSTEM, AUDITOR_SYSTEM, ADJUDICATOR_SYSTEM,
    LocalLLM, _append_cache, _load_cache, _parse_json_object, _run_agent_record,
    _resolve_model_revision, _usage, _verify_evidence, run_llm_benchmarks,
)


SUPPORT = "Gravity pulls objects toward Earth."
RECORD = {"id": "test:unit", "question": "What pulls objects toward Earth?",
          "support": SUPPORT, "correct_answer": "gravity"}


def config():
    return SimpleNamespace(seed=42, llm_max_input_tokens=4096,
                           llm_max_new_tokens=96, agent_max_new_tokens=384,
                           trace_examples=5)


def candidate(**updates):
    value = {"answer": "gravity", "evidence": SUPPORT,
             "justification": "The quoted passage explicitly identifies gravity."}
    value.update(updates)
    return json.dumps(value)


def audit(**updates):
    value = {"flags": {name: False for name in
                       ("coreference", "scope", "terminology", "entailment")},
             "critique": "The candidate agrees with the supplied evidence.",
             "recommended_action": "keep", "revised_answer": "gravity", "evidence": SUPPORT}
    value.update(updates)
    return json.dumps(value)


def adjudication(**updates):
    value = {"decision": "reject", "answer": "gravity", "evidence": SUPPORT,
             "reason": "The original candidate is directly supported."}
    value.update(updates)
    return json.dumps(value)


class FakeBackendForUnitTestsOnly:
    """Deterministic fabricated responses for checking code, never model quality."""

    def __init__(self, replies=None):
        self.requests = []
        self.replies = list(replies) if replies is not None else None
        self.identity = {"model": "TEST-FAKE-BACKEND-NOT-AN-EVALUATION",
                         "resolved_revision": "unit-test-revision-1", "max_new_tokens": 96}

    def generate(self, messages, max_new_tokens=None):
        self.requests.append(deepcopy(messages))
        if self.replies is not None:
            text = self.replies.pop(0)
        else:
            text = {ANSWER_SYSTEM: "gravity", CANDIDATE_SYSTEM: candidate(),
                    AUDITOR_SYSTEM: audit(), ADJUDICATOR_SYSTEM: adjudication()}[messages[0]["content"]]
        return {"text": text, "raw_text": text, "input_tokens": 11,
                "output_tokens": 7, "calls": 1, "seconds": 0.01,
                "messages": deepcopy(messages), "effective_messages": deepcopy(messages),
                "prompt_budget": {"dropped_demonstrations": 0},
                "cache_hit": False, "new_calls": 1}


class LLMProtocolTests(unittest.TestCase):
    def test_transformers5_config_without_commit_hash_resolves_cached_snapshot(self):
        sha = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
        cached = str(Path("unit-cache") / "snapshots" / sha / "config.json")
        with patch("huggingface_hub.try_to_load_from_cache", return_value=cached), \
                patch("huggingface_hub.HfApi") as api:
            resolved = _resolve_model_revision("Qwen/Qwen3-1.7B", "main", "unit-cache", SimpleNamespace())
        self.assertEqual(resolved, sha)
        api.assert_not_called()

    def test_json_fences_are_accepted_without_repairing_missing_fields(self):
        parsed, error = _parse_json_object("```json\n" + candidate() + "\n```", ("answer", "evidence"))
        self.assertIsNone(error)
        self.assertEqual(parsed["answer"], "gravity")
        _, error = _parse_json_object('{"answer":"gravity"}', ("answer", "evidence"))
        self.assertIn("evidence", error)
        self.assertEqual(_parse_json_object("not JSON", ("answer",))[0], None)

    def test_empty_or_invented_evidence_cannot_pass_substring_verification(self):
        self.assertFalse(_verify_evidence("gravity", "", SUPPORT, SUPPORT)["valid"])
        self.assertFalse(_verify_evidence("", SUPPORT, SUPPORT, SUPPORT)["valid"])
        self.assertFalse(_verify_evidence("gravity", "Gravity causes everything.", SUPPORT, SUPPORT)["valid"])
        self.assertFalse(_verify_evidence("gravity", SUPPORT, SUPPORT, "Gravity")["valid"])
        self.assertTrue(_verify_evidence("gravity", SUPPORT, SUPPORT, SUPPORT)["valid"])

    def test_all_three_agents_are_called_and_no_gold_answer_field_is_sent(self):
        backend = FakeBackendForUnitTestsOnly()
        row = _run_agent_record(config(), backend, RECORD)
        self.assertEqual(len(backend.requests), 3)
        self.assertEqual(row["calls"], 3)
        self.assertTrue(row["final_valid"])
        self.assertEqual(row["prediction"], "gravity")
        for messages in backend.requests:
            payload = json.loads(messages[-1]["content"])
            self.assertEqual(payload["question"], RECORD["question"])
            self.assertEqual(payload["support"], SUPPORT)
            self.assertNotIn("correct_answer", payload)
        self.assertEqual([trace["agent"] for trace in row["trace"]],
                         ["evidence_specialist", "independent_auditor", "final_adjudicator"])

    def test_bad_final_json_is_an_empty_prediction_not_a_candidate_fallback(self):
        backend = FakeBackendForUnitTestsOnly([candidate(), audit(), "{truncated"])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertEqual(row["calls"], 3)
        self.assertFalse(row["final_valid"])
        self.assertEqual(row["candidate_answer"], "gravity")
        self.assertEqual(row["prediction"], "")
        self.assertIsNotNone(row["trace"][2]["parse_error"])

    def test_grounded_consistent_final_without_optional_reason_is_accepted(self):
        final = json.loads(adjudication(decision="adopt"))
        final.pop("reason")
        backend = FakeBackendForUnitTestsOnly([candidate(), audit(), json.dumps(final)])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertTrue(row["final_valid"])
        self.assertEqual(row["prediction"], "gravity")
        self.assertIsNone(row["trace"][2]["parse_error"])
        self.assertIn("reason_missing", row["trace"][2]["warnings"])
        self.assertNotIn("reason", row["trace"][2]["parsed"])
        self.assertEqual(len(backend.requests), 3)

    def test_missing_required_final_answer_is_still_rejected(self):
        final = json.loads(adjudication())
        final.pop("answer")
        backend = FakeBackendForUnitTestsOnly([candidate(), audit(), json.dumps(final)])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertFalse(row["final_valid"])
        self.assertEqual(row["prediction"], "")
        self.assertIn("answer", row["trace"][2]["parse_error"])

    def test_audit_flags_require_booleans_and_final_adoption_requires_valid_audit(self):
        bad_flags = {name: "false" for name in
                     ("coreference", "scope", "terminology", "entailment")}
        backend = FakeBackendForUnitTestsOnly([
            candidate(), audit(flags=bad_flags), adjudication(decision="adopt")])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertFalse(row["auditor_valid"])
        self.assertFalse(row["final_valid"])
        self.assertEqual(row["prediction"], "")
        self.assertTrue(all(flag is None for flag in row["correction_flags"].values()))

    def test_keep_cannot_silently_change_the_audited_answer(self):
        backend = FakeBackendForUnitTestsOnly([
            candidate(), audit(revised_answer="magnetism"),
            adjudication(decision="adopt", answer="magnetism")])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertFalse(row["auditor_valid"])
        self.assertFalse(row["final_valid"])

    def test_adjudicator_cannot_use_a_quote_absent_from_the_supplied_support(self):
        backend = FakeBackendForUnitTestsOnly([
            candidate(), audit(), adjudication(evidence="Gravity is an invisible rope.")])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertFalse(row["final_valid"])
        self.assertEqual(row["prediction"], "")

    def test_real_auditor_call_can_repair_an_invalid_candidate(self):
        backend = FakeBackendForUnitTestsOnly([
            "invalid candidate JSON", audit(recommended_action="revise"),
            adjudication(decision="adopt")])
        row = _run_agent_record(config(), backend, RECORD)
        self.assertFalse(row["candidate_valid"])
        self.assertTrue(row["final_valid"])
        self.assertEqual(row["prediction"], "gravity")
        self.assertEqual(len(backend.requests), 3)

    def test_prompt_budget_preserves_question_and_discards_demos_before_context(self):
        llm = LocalLLM(config(), "cpu", Path("unused-unit-test-cache"))
        llm._identity = {"max_input_tokens": 180, "context_window": 4096}
        # Character counting isolates the budgeting algorithm from tokenizers.
        llm._render = lambda messages: (
            json.dumps(messages), len(json.dumps(messages)))
        question = "KEEP THIS QUESTION"
        support = "Evidence. " * 50
        messages = [{"role": "system", "content": "Use support."},
                    {"role": "user", "content": "Old demonstration " * 20},
                    {"role": "assistant", "content": "Old training answer"},
                    {"role": "user", "content": json.dumps({"question": question, "support": support})}]
        effective, _, budget = llm._budget_messages(messages, 96)
        payload = json.loads(effective[-1]["content"])
        self.assertEqual(payload["question"], question)
        self.assertTrue(support.startswith(payload["support"]))
        self.assertLess(len(payload["support"]), len(support))
        self.assertEqual(budget["dropped_demonstrations"], 1)
        self.assertLessEqual(budget["effective_input_tokens"], budget["input_limit"])

    def test_cache_resume_and_revision_record_and_demo_changes_invalidate_results(self):
        train = [{"id": f"train:{i}", "question": f"Train question {i}",
                  "support": f"Train support {i}", "correct_answer": f"TRAIN_ONLY_GOLD_{i}"}
                 for i in range(3)]
        test = [{**RECORD, "correct_answer": "HELD_OUT_GOLD_MUST_NOT_BE_IN_PROMPT"}]
        backend = FakeBackendForUnitTestsOnly()
        with tempfile.TemporaryDirectory() as temporary:
            arguments = (config(), "cpu", train, test, Path(temporary), Path(temporary) / "hf")
            first = run_llm_benchmarks(*arguments, llm=backend)
            self.assertEqual(len(backend.requests), 2)
            self.assertEqual(first["few_shot"]["requested_shots"], 3)
            demo_messages = backend.requests[1]
            self.assertEqual(sum(m["role"] == "assistant" for m in demo_messages), 3)
            self.assertNotIn(test[0]["correct_answer"], json.dumps(demo_messages))
            resumed = run_llm_benchmarks(*arguments, llm=backend)
            self.assertEqual(len(backend.requests), 2)
            self.assertEqual(resumed["few_shot"]["usage"]["new_calls"], 0)
            backend.identity["resolved_revision"] = "unit-test-revision-2"
            run_llm_benchmarks(*arguments, llm=backend)
            self.assertEqual(len(backend.requests), 4)
            test[0]["support"] += " Changed evidence."
            run_llm_benchmarks(*arguments, llm=backend)
            self.assertEqual(len(backend.requests), 6)
            train[0]["correct_answer"] = "CHANGED_TRAIN_DEMONSTRATION"
            run_llm_benchmarks(*arguments, llm=backend)
            self.assertEqual(len(backend.requests), 7)  # zero-shot reused, few-shot invalidated

    def test_partial_jsonl_tail_is_reported_and_does_not_destroy_valid_cache_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.jsonl"
            row = {"cache_fingerprint": "request-one", "prediction": "gravity"}
            _append_cache(path, "request-one", row)
            with path.open("a", encoding="utf-8") as stream:
                stream.write('{"interrupted":')
            _append_cache(path, "request-two", {"cache_fingerprint": "request-two"})
            cache, errors = _load_cache(path)
            self.assertEqual(set(cache), {"request-one", "request-two"})
            self.assertEqual(len(errors), 1)

    def test_partial_call_cache_reuse_is_not_counted_as_new_generation(self):
        usage = _usage([{"calls": 3, "input_tokens": 33, "output_tokens": 21,
                         "seconds": 0.03, "new_calls": 1, "new_input_tokens": 11,
                         "new_output_tokens": 7, "new_seconds": 0.01, "cache_hit": False}])
        self.assertEqual(usage["calls"], 3)
        self.assertEqual(usage["new_calls"], 1)
        self.assertEqual(usage["new_input_tokens"], 11)


if __name__ == "__main__":
    unittest.main()
