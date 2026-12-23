import unittest

from app import build_final_report, run_agent_workflow


def chat_response(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


class FakeModel:
    def __init__(self, responses: list[str]) -> None:
        self.responses = iter(responses)
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> dict:
        self.messages.append(messages)
        return chat_response(next(self.responses))


class AgentWorkflowTests(unittest.TestCase):
    def test_coach_receives_the_analysts_report(self) -> None:
        analysis = (
            "- Target Role: Junior Analyst\n"
            "- Existing Strengths: Excel\n"
            "- Critical Skill Gaps (Must-Haves): SQL\n"
            "- Nice-to-Have Skills: Python"
        )
        model = FakeModel([analysis, "Four-week roadmap"])

        received_analysis, roadmap = run_agent_workflow(
            model, "I know Excel and want to be a Junior Analyst."
        )

        self.assertEqual(received_analysis, analysis)
        self.assertEqual(roadmap, "Four-week roadmap")
        self.assertIn(analysis, model.messages[1][1]["content"])
        self.assertEqual(len(model.messages), 2)

    def test_clarification_skips_the_coach_agent(self) -> None:
        clarification = (
            "NEEDS_CLARIFICATION\n1. What skills do you have?\n"
            "2. Which role are you targeting?"
        )
        model = FakeModel([clarification, "This must not be used"])

        received_analysis, roadmap = run_agent_workflow(model, "I need a job.")

        self.assertEqual(received_analysis, clarification)
        self.assertIsNone(roadmap)
        self.assertEqual(len(model.messages), 1)

    def test_final_report_contains_both_agents(self) -> None:
        report = build_final_report("Gap analysis", "Career roadmap")

        self.assertIn("Gap analysis", report)
        self.assertIn("Career roadmap", report)
        self.assertIn("Agent 1", report)
        self.assertIn("Agent 2", report)


if __name__ == "__main__":
    unittest.main()
