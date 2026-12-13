"""single-v2: the single run's one program may span several responses with no execution feedback."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from pde_rsi import modular
from pde_rsi.code_agents import ONE_SHOT_MULTI_PROMPT_VERSION, CodeVersion, request_one_shot
from pde_rsi.model_backend import ModelCallError, ModelConfig
from pde_rsi.runner import Budget
from pde_rsi.storage import PROJECT_ROOT
from tests.test_modular import ROUTER, WORKFLOW, FakeModular, part
from tests.test_harness_v3 import TASKS

CONFIG = ModelConfig("http://localhost:9999/v1", "mock-frozen-model")


def response(updates, more):
    return {"proposal": {"hypothesis": "h", "program_updates": updates, "next_improvement_policy": None,
                         "memory_update": "", **({"more_parts": True} if more else {})},
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "resolved_model": CONFIG.model, "wall_seconds": 0.0}


class PartsBackend:
    """Response 1: router + heat, more_parts. Response 2: cut off. Response 3: caputo, the last part."""
    def __init__(self, config):
        self.config, self.calls, self.requests = config, 0, []

    def complete(self, messages, schema, directory, timeout):
        self.calls += 1
        self.requests.append(copy.deepcopy(messages))
        if self.calls == 1:
            return response([{"family": "identify", "change_summary": "router", "code": ROUTER},
                             {"family": "heat", "change_summary": "heat", "code": part("heat", "GOOD")}], True)
        if self.calls == 2:
            raise ModelCallError("Model call failed: incomplete_response", call_attempted=True)
        return response([{"family": "caputo", "change_summary": "caputo", "code": part("caputo", "GOOD")}], False)


class SingleV2Tests(unittest.TestCase):
    def test_program_spans_responses_without_execution_feedback(self):
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)
        backend = PartsBackend(CONFIG)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            version = request_one_shot(Path(temporary)/"single", starting, TASKS["evolution"], TASKS["development"],
                                       backend, FakeModular(), budget=Budget(1000, 300), parts_per_response=3)
            record = json.loads((Path(temporary)/"single/one_shot.json").read_text())
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["prompt_version"], ONE_SHOT_MULTI_PROMPT_VERSION)
        self.assertEqual(record["responses"], 2)
        self.assertIn("GOOD", version.program["heat"])
        self.assertIn("GOOD", version.program["caputo"])
        later = " ".join(m["content"] for m in backend.requests[2][-3:])
        self.assertIn("Kept.", later)
        self.assertIn("program_so_far", later)  # earlier parts are visible in full despite compaction
        self.assertIn("cut off at the output limit", later)
        self.assertNotIn("diagnostics\": [{", backend.requests[2][-1]["content"])  # no test results in between

    def test_unfinished_program_is_not_frozen(self):
        starting = CodeVersion(CONFIG.model, program=modular.starting_program(), improvement_workflow=WORKFLOW)

        class Endless(PartsBackend):
            def complete(self, messages, schema, directory, timeout):
                self.calls += 1
                return response([{"family": "heat", "change_summary": "h", "code": part("heat", f"GOOD{self.calls}")}],
                                True)
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT/".runtime/tmp") as temporary:
            version = request_one_shot(Path(temporary)/"single", starting, TASKS["evolution"], TASKS["development"],
                                       Endless(CONFIG), FakeModular(), budget=Budget(1000, 300), parts_per_response=3)
            record = json.loads((Path(temporary)/"single/one_shot.json").read_text())
        self.assertEqual(record["status"], "incomplete_program")
        self.assertEqual(version.program, starting.program)


if __name__ == "__main__":
    unittest.main()
