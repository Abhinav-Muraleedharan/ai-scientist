"""
Agent implementations — each agent wraps a system prompt and handles I/O formatting.
"""

import re
import json
import logging
from dataclasses import dataclass, field

from llm_client import LLMClient
from gpu_executor import ExecutionResult
from config import ScaleStage
import config

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    agent_name: str
    output: str
    metadata: dict = field(default_factory=dict)


def extract_code_block(text: str) -> str:
    """Extract Python code from a markdown code block."""
    match = re.search(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\s*\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_json_block(text: str) -> dict | None:
    """Extract a JSON block from markdown."""
    match = re.search(r"```json\s*\n(.*?)```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    return None


def _banner(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}\n")


# ─── Proposer ──────────────────────────────────────────────────────────────────

class ProposerAgent:
    """Takes a research idea → detailed proposal."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, idea: str) -> AgentResult:
        _banner("PROPOSER AGENT — Generating Research Proposal")
        output = self.llm.call(
            system_prompt=config.PROPOSER_SYSTEM,
            user_message=f"Research idea:\n\n{idea}",
        )
        return AgentResult(agent_name="proposer", output=output)


# ─── Reviewer ──────────────────────────────────────────────────────────────────

class ReviewerAgent:
    """Reviews a proposal → critical feedback + feasibility score."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, proposal: str) -> AgentResult:
        _banner("REVIEWER AGENT — Peer Review")
        output = self.llm.call(
            system_prompt=config.REVIEWER_SYSTEM,
            user_message=f"Please review the following research proposal:\n\n{proposal}",
        )
        score = None
        m = re.search(r"(\d+)\s*/\s*10", output)
        if m:
            score = int(m.group(1))
        return AgentResult(agent_name="reviewer", output=output, metadata={"feasibility_score": score})


# ─── Scaling Planner ───────────────────────────────────────────────────────────

class ScalingPlannerAgent:
    """Decides how to proceed between scaling stages based on previous results."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(
        self,
        proposal: str,
        review: str,
        next_stage: ScaleStage,
        previous_stage_name: str | None = None,
        previous_results: str | None = None,
    ) -> AgentResult:
        _banner(f"SCALING PLANNER — Planning stage: {next_stage.name}")

        parts = [
            f"## Research Proposal\n\n{proposal}",
            f"## Peer Review\n\n{review}",
        ]

        if previous_results:
            parts.append(f"## Previous Stage ({previous_stage_name}) Results\n\n{previous_results}")
        else:
            parts.append("## Previous Stage\nNo previous stage — this is the first run.")

        parts.append(f"## Next Stage Specification\n\n{next_stage.to_prompt()}")
        parts.append("\nAnalyze and produce a scaling plan for the next stage.")

        user_msg = "\n\n".join(parts)
        output = self.llm.call(
            system_prompt=config.SCALING_PLANNER_SYSTEM,
            user_message=user_msg,
        )

        # Extract decision from the ## Decision section (or fallback to full output)
        decision = "PROCEED"
        upper_output = output.upper()
        if "## DECISION" in upper_output:
            decision_section = upper_output.split("## DECISION")[-1]
        else:
            decision_section = upper_output

        # Check in priority order: STOP > REVISE > PROCEED
        if "STOP" in decision_section:
            decision = "STOP"
        elif "REVISE" in decision_section:
            decision = "REVISE"
        elif "PROCEED" in decision_section:
            decision = "PROCEED"

        scaling_mods = extract_json_block(output)

        return AgentResult(
            agent_name="scaling_planner",
            output=output,
            metadata={
                "decision": decision,
                "scaling_modifications": scaling_mods,
                "next_stage": next_stage.name,
            },
        )


# ─── Engineer ──────────────────────────────────────────────────────────────────

class EngineerAgent:
    """Writes implementation code for a specific scaling stage."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(
        self,
        proposal: str,
        review: str,
        stage: ScaleStage,
        scaling_plan: str = "",
        previous_code: str = "",
        previous_results: str = "",
    ) -> AgentResult:
        _banner(f"ENGINEER AGENT — Writing Code for stage: {stage.name}")

        parts = [
            f"## Research Proposal\n\n{proposal}",
            f"## Peer Review\n\n{review}",
            f"## Scaling Stage\n\n{stage.to_prompt()}",
        ]

        if scaling_plan:
            parts.append(f"## Scaling Plan for this Stage\n\n{scaling_plan}")

        if previous_code:
            parts.append(
                f"## Previous Stage Code (adapt and scale up)\n\n```python\n{previous_code}\n```"
            )

        if previous_results:
            parts.append(f"## Previous Stage Results (use to set hyperparameters)\n\n{previous_results}")

        parts.append(
            "\nWrite the complete Python script for this stage. "
            "Respect all stage constraints. If there's previous code, evolve it "
            "for this stage's scale rather than starting from scratch."
        )

        raw = self.llm.call(
            system_prompt=config.ENGINEER_SYSTEM,
            user_message="\n\n".join(parts),
        )
        code = extract_code_block(raw)

        return AgentResult(
            agent_name="engineer", output=code,
            metadata={"raw_response": raw, "lines": len(code.splitlines()), "stage": stage.name},
        )


# ─── Debugger ──────────────────────────────────────────────────────────────────

class DebuggerAgent:
    """Fixes code based on error output."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, code: str, error_output: str, attempt: int) -> AgentResult:
        _banner(f"DEBUGGER AGENT — Fix Attempt #{attempt}")
        raw = self.llm.call(
            system_prompt=config.DEBUGGER_SYSTEM,
            user_message=(
                f"## Code\n\n```python\n{code}\n```\n\n"
                f"## Error Output\n\n```\n{error_output}\n```\n\n"
                f"Debug attempt #{attempt}. Fix the code."
            ),
        )
        fixed = extract_code_block(raw)
        return AgentResult(
            agent_name="debugger", output=fixed,
            metadata={"attempt": attempt, "raw_response": raw},
        )


# ─── Analyst ───────────────────────────────────────────────────────────────────

class AnalystAgent:
    """Analyzes results from one or multiple scaling stages."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, stage_results: list[dict]) -> AgentResult:
        """
        stage_results: list of dicts with keys:
            stage_name, code, stdout, stderr, results_json, execution_time
        """
        _banner("ANALYST AGENT — Results Analysis")

        parts = []
        for sr in stage_results:
            section = [f"### Stage: {sr['stage_name']}"]
            section.append(f"Execution time: {sr['execution_time']:.1f}s")
            if sr.get("code"):
                # Include abbreviated code (first 50 lines)
                code_lines = sr["code"].splitlines()[:50]
                section.append(f"Code (first 50 lines):\n```python\n" + "\n".join(code_lines) + "\n```")
            if sr.get("stdout"):
                section.append(f"Stdout (last 80 lines):\n```\n" + "\n".join(sr["stdout"].splitlines()[-80:]) + "\n```")
            if sr.get("results_json"):
                section.append(f"results.json:\n```json\n{json.dumps(sr['results_json'], indent=2)}\n```")
            parts.append("\n".join(section))

        user_msg = "Analyze the following experiment results across scaling stages:\n\n" + "\n\n---\n\n".join(parts)

        output = self.llm.call(
            system_prompt=config.ANALYST_SYSTEM,
            user_message=user_msg,
        )
        return AgentResult(agent_name="analyst", output=output)


# ─── Writer ────────────────────────────────────────────────────────────────────

class WriterAgent:
    """Writes the final research paper."""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(
        self,
        proposal: str,
        review: str,
        stage_results: list[dict],
        analysis: str,
        figures: list[dict] | None = None,
    ) -> AgentResult:
        _banner("WRITER AGENT — Writing Paper")

        # Summarize code from the largest stage
        final_code = stage_results[-1].get("code", "") if stage_results else ""
        code_summary = "\n".join(final_code.splitlines()[:100]) if final_code else "(no code)"

        user_msg = (
            f"Write a complete research paper.\n\n"
            f"## Research Proposal\n\n{proposal}\n\n"
            f"## Peer Review\n\n{review}\n\n"
            f"## Implementation (final stage, first 100 lines)\n\n```python\n{code_summary}\n```\n\n"
            f"## Results Analysis\n\n{analysis}"
        )

        if figures:
            fig_section = "\n\n## Available Figures\n\nThe following figures have been auto-generated and are available for inclusion. Use \\includegraphics{figures/FILENAME} and \\ref{LABEL} to reference them:\n\n"
            for fig in figures:
                fig_section += (
                    f"- File: {fig['filename']}, Label: {fig['label']}, "
                    f"Caption: {fig['caption']}, Description: {fig['description']}\n"
                )
            user_msg += fig_section

        output = self.llm.call(
            system_prompt=config.WRITER_SYSTEM,
            user_message=user_msg,
            max_tokens=config.MAX_TOKENS,
        )
        return AgentResult(agent_name="writer", output=output)
