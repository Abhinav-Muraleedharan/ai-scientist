"""
AI Scientist Pipeline Orchestrator — Progressive Scaling Edition
────────────────────────────────────────────────────────────────
Runs the full pipeline with multi-stage scaling:

  idea → proposal → review
    → for each scale stage:
        scaling_plan → engineer → execute → (debug loop)
    → analyze all results → write paper
"""

import json
import time
import logging
import subprocess
import shutil
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime

from llm_client import LLMClient
from gpu_executor import (
    LocalExecutor,
    GPUExecutor,
    ExecutionResult,
    create_executor,
)
from agents import (
    ProposerAgent,
    ReviewerAgent,
    ScalingPlannerAgent,
    EngineerAgent,
    DebuggerAgent,
    AnalystAgent,
    WriterAgent,
    AgentResult,
    extract_code_block,
)
from config import GPUConfig, ScaleStage, DEFAULT_STAGES
from figure_generator import generate_figures
import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@dataclass
class StageResult:
    """Tracks results for a single scaling stage."""
    stage_name: str
    code: str = ""
    exec_result: ExecutionResult | None = None
    debug_attempts: int = 0
    scaling_plan: str = ""
    decision: str = ""  # PROCEED / REVISE / STOP
    skipped: bool = False
    error: str = ""

    @property
    def success(self) -> bool:
        return self.exec_result is not None and self.exec_result.success

    def to_summary(self) -> dict:
        return {
            "stage_name": self.stage_name,
            "code": self.code,
            "stdout": self.exec_result.stdout if self.exec_result else "",
            "stderr": self.exec_result.stderr if self.exec_result else "",
            "results_json": self.exec_result.results_json if self.exec_result else None,
            "execution_time": self.exec_result.execution_time if self.exec_result else 0,
            "debug_attempts": self.debug_attempts,
            "success": self.success,
            "skipped": self.skipped,
        }


@dataclass
class PipelineState:
    """Full pipeline state."""
    idea: str
    start_time: str = ""
    end_time: str = ""
    status: str = "initialized"
    proposal: str = ""
    review: str = ""
    stage_results: list = field(default_factory=list)  # list of StageResult
    analysis: str = ""
    paper: str = ""
    error: str = ""
    total_debug_attempts: int = 0


class Pipeline:
    """
    Orchestrates the full AI Scientist pipeline with progressive scaling.

    Usage:
        pipeline = Pipeline(
            idea="...",
            gpu_config=GPUConfig(host="...", key_path="~/.ssh/id_rsa"),
            stages=[...],  # or use defaults
        )
        pipeline.run()
    """

    def __init__(
        self,
        idea: str,
        api_key: str | None = None,
        gpu_config: GPUConfig | None = None,
        stages: list[ScaleStage] | None = None,
        output_dir: str = config.OUTPUT_DIR,
        max_debug_attempts: int = config.MAX_DEBUG_ATTEMPTS,
    ):
        self.idea = idea
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_debug = max_debug_attempts
        self.gpu_config = gpu_config
        self.stages = stages or DEFAULT_STAGES

        # LLM + agents
        self.llm = LLMClient(api_key=api_key)
        self.proposer = ProposerAgent(self.llm)
        self.reviewer = ReviewerAgent(self.llm)
        self.planner = ScalingPlannerAgent(self.llm)
        self.engineer = EngineerAgent(self.llm)
        self.debugger = DebuggerAgent(self.llm)
        self.analyst = AnalystAgent(self.llm)
        self.writer = WriterAgent(self.llm)

        # GPU executor (connect once, reuse)
        self._gpu_executor: GPUExecutor | None = None
        self._gpu_info: str = ""

        self.state = PipelineState(idea=idea)

    def run(self) -> PipelineState:
        """Run the full pipeline. Returns final state."""
        self.state.start_time = datetime.now().isoformat()
        self.state.status = "running"
        t0 = time.time()

        try:
            # ── Step 1: Proposal ───────────────────────────────────────
            self._log_step(1, "PROPOSAL GENERATION")
            result = self.proposer.run(self.idea)
            self.state.proposal = result.output
            self._save("01_proposal.md", result.output)

            # ── Step 2: Review ─────────────────────────────────────────
            self._log_step(2, "PEER REVIEW")
            result = self.reviewer.run(self.state.proposal)
            self.state.review = result.output
            self._save("02_review.md", result.output)
            score = result.metadata.get("feasibility_score")
            if score:
                print(f"\n  Feasibility score: {score}/10")

            # ── Step 3: Setup GPU (if needed) ──────────────────────────
            if self.gpu_config and self.gpu_config.host:
                self._log_step(3, "GPU SETUP")
                self._setup_gpu()
            else:
                print("\n  No GPU config — GPU stages will be skipped or run locally.")

            # ── Step 4: Progressive Scaling ────────────────────────────
            self._log_step(4, "PROGRESSIVE SCALING")
            completed_stages: list[StageResult] = []
            previous_code = ""
            previous_results_summary = ""

            for i, stage in enumerate(self.stages):
                stage_dir = self.output_dir / f"stage_{stage.name}"
                stage_dir.mkdir(parents=True, exist_ok=True)

                print(f"\n{'─' * 60}")
                print(f"  STAGE {i + 1}/{len(self.stages)}: {stage.name.upper()}")
                print(f"  {stage.description}")
                print(f"{'─' * 60}")

                # Skip GPU stages if no GPU configured
                if stage.gpu_required and not self._gpu_available():
                    print(f"\n  ⚠ Skipping stage '{stage.name}' — no GPU available.")
                    sr = StageResult(stage_name=stage.name, skipped=True)
                    completed_stages.append(sr)
                    continue

                # ── Scaling planner ─────────────────────────────────────
                prev_name = completed_stages[-1].stage_name if completed_stages else None
                plan_result = self.planner.run(
                    proposal=self.state.proposal,
                    review=self.state.review,
                    next_stage=stage,
                    previous_stage_name=prev_name,
                    previous_results=previous_results_summary or None,
                )
                self._save(f"stage_{stage.name}/scaling_plan.md", plan_result.output)

                decision = plan_result.metadata.get("decision", "PROCEED")
                print(f"\n  Scaling decision: {decision}")

                if decision == "STOP":
                    print(f"  Planner decided to STOP. Ending scaling.")
                    sr = StageResult(
                        stage_name=stage.name, scaling_plan=plan_result.output,
                        decision=decision, skipped=True,
                    )
                    completed_stages.append(sr)
                    break

                # ── Engineer writes code ────────────────────────────────
                eng_result = self.engineer.run(
                    proposal=self.state.proposal,
                    review=self.state.review,
                    stage=stage,
                    scaling_plan=plan_result.output,
                    previous_code=previous_code,
                    previous_results=previous_results_summary,
                )
                code = eng_result.output
                self._save(f"stage_{stage.name}/code.py", code)

                # ── Execute + debug loop ────────────────────────────────
                exec_result, final_code, debug_count = self._execute_with_debug(
                    code=code,
                    stage=stage,
                    stage_dir=stage_dir,
                )

                self.state.total_debug_attempts += debug_count

                sr = StageResult(
                    stage_name=stage.name,
                    code=final_code,
                    exec_result=exec_result,
                    debug_attempts=debug_count,
                    scaling_plan=plan_result.output,
                    decision=decision,
                )
                completed_stages.append(sr)

                # Save stage outputs
                if exec_result:
                    self._save(f"stage_{stage.name}/stdout.txt", exec_result.stdout)
                    if exec_result.stderr:
                        self._save(f"stage_{stage.name}/stderr.txt", exec_result.stderr)
                    if exec_result.results_json:
                        self._save(
                            f"stage_{stage.name}/results.json",
                            json.dumps(exec_result.results_json, indent=2),
                        )

                # Update context for next stage
                if sr.success:
                    previous_code = final_code
                    previous_results_summary = exec_result.summary()
                    print(f"\n  ✓ Stage '{stage.name}' completed successfully.")
                else:
                    print(f"\n  ✗ Stage '{stage.name}' failed. Continuing to next stage...")
                    # Still pass the code forward for the engineer to fix
                    previous_code = final_code

            self.state.stage_results = [sr.to_summary() for sr in completed_stages]

            # ── Step 5: Analysis ───────────────────────────────────────
            self._log_step(5, "RESULTS ANALYSIS")
            successful_summaries = [
                sr.to_summary() for sr in completed_stages
                if not sr.skipped and sr.exec_result is not None
            ]
            if successful_summaries:
                analysis_result = self.analyst.run(successful_summaries)
                self.state.analysis = analysis_result.output
                self._save("05_analysis.md", analysis_result.output)
            else:
                self.state.analysis = "No stages completed successfully."
                print("  No successful stages to analyze.")

            # ── Step 6: Figure Generation ─────────────────────────────
            self._log_step(6, "FIGURE GENERATION")
            figures: list[dict] = []
            if successful_summaries:
                try:
                    figures = generate_figures(successful_summaries, self.output_dir)
                    print(f"  Generated {len(figures)} figures.")
                    for fig in figures:
                        print(f"    - {fig['filename']}: {fig['description']}")
                except Exception as e:
                    logger.warning(f"Figure generation failed: {e}")
                    print(f"  Figure generation failed (non-fatal): {e}")
            else:
                print("  No successful stages — skipping figure generation.")

            # ── Step 7: Paper Writing (LaTeX) ─────────────────────────
            self._log_step(7, "PAPER WRITING (LaTeX)")
            writer_result = self.writer.run(
                proposal=self.state.proposal,
                review=self.state.review,
                stage_results=successful_summaries,
                analysis=self.state.analysis,
                figures=figures or None,
            )
            self.state.paper = writer_result.output
            self._save("07_paper.tex", writer_result.output)

            # ── Step 8: PDF Compilation ───────────────────────────────
            self._log_step(8, "PDF COMPILATION")
            self._compile_latex()

            self.state.status = "success"

        except Exception as e:
            self.state.status = "failed"
            self.state.error = str(e)
            logger.exception("Pipeline failed")

        finally:
            self._cleanup_gpu()
            self.state.end_time = datetime.now().isoformat()
            elapsed = time.time() - t0
            self._save_state()

            print(f"\n{'=' * 70}")
            print(f"  PIPELINE {self.state.status.upper()}")
            print(f"  Total time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")
            print(f"  Stages completed: {sum(1 for sr in self.state.stage_results if sr.get('success'))}/{len(self.stages)}")
            print(f"  Total debug attempts: {self.state.total_debug_attempts}")
            print(f"  Outputs: {self.output_dir.resolve()}")
            print(f"{'=' * 70}\n")

        return self.state

    # ─── GPU Management ────────────────────────────────────────────────────

    def _setup_gpu(self) -> None:
        """Connect to GPU and run setup."""
        try:
            self._gpu_executor = GPUExecutor(
                gpu_config=self.gpu_config,
                local_output_dir=str(self.output_dir / "gpu_workspace"),
            )
            self._gpu_executor.connect()
            self._gpu_info = self._gpu_executor.setup_remote()
            print(f"\n  GPU connected: {self._gpu_info}")
        except Exception as e:
            logger.warning(f"GPU setup failed: {e}")
            print(f"\n  ⚠ GPU setup failed: {e}. GPU stages will run locally.")
            self._gpu_executor = None

    def _gpu_available(self) -> bool:
        return self._gpu_executor is not None

    def _cleanup_gpu(self) -> None:
        if self._gpu_executor:
            try:
                self._gpu_executor.disconnect()
            except Exception:
                pass

    # ─── Execution + Debug Loop ────────────────────────────────────────────

    def _execute_with_debug(
        self,
        code: str,
        stage: ScaleStage,
        stage_dir: Path,
    ) -> tuple[ExecutionResult | None, str, int]:
        """
        Execute code (locally or on GPU), debug if needed.
        Returns (exec_result, final_code, debug_count).
        """
        current_code = code
        debug_count = 0
        exec_result = None

        # Choose executor
        if stage.run_local or not self._gpu_available():
            executor = LocalExecutor(
                work_dir=str(stage_dir / "workspace"),
                timeout=stage.max_runtime_minutes * 60 + 60,  # buffer
            )
        else:
            executor = self._gpu_executor
            # Update local output dir for this stage
            executor.local_output_dir = stage_dir / "workspace"
            executor.local_output_dir.mkdir(parents=True, exist_ok=True)

        for attempt in range(self.max_debug + 1):
            print(f"\n  Execution attempt {attempt + 1} (stage: {stage.name}) ...")

            exec_result = executor.execute(
                code=current_code,
                filename=f"experiment_{stage.name}.py",
                extra_args=f"--epochs {stage.max_epochs} --batch-size {stage.max_batch_size}",
            )

            # Print output summary
            if exec_result.stdout:
                lines = exec_result.stdout.strip().splitlines()
                if len(lines) > 40:
                    print(f"  ... ({len(lines) - 40} lines omitted)")
                    print("\n".join(f"    {l}" for l in lines[-40:]))
                else:
                    print("\n".join(f"    {l}" for l in lines))

            if exec_result.success:
                print(f"\n  ✓ Executed in {exec_result.execution_time:.1f}s")
                return exec_result, current_code, debug_count

            # Failed
            print(f"\n  ✗ Failed (rc={exec_result.return_code})")
            if exec_result.stderr:
                err_lines = exec_result.stderr.strip().splitlines()[-20:]
                print("  stderr:")
                print("\n".join(f"    {l}" for l in err_lines))

            if attempt >= self.max_debug:
                print(f"  Max debug attempts ({self.max_debug}) reached.")
                return exec_result, current_code, debug_count

            # Debug
            debug_count += 1
            error_text = exec_result.stderr or exec_result.stdout
            fix = self.debugger.run(current_code, error_text, debug_count)
            current_code = fix.output
            self._save(f"stage_{stage.name}/code_debug_{debug_count}.py", current_code)

        return exec_result, current_code, debug_count

    # ─── LaTeX Compilation ─────────────────────────────────────────────────

    def _compile_latex(self) -> None:
        """Compile 07_paper.tex to PDF using pdflatex (if available)."""
        tex_file = self.output_dir / "07_paper.tex"
        if not tex_file.exists():
            print("  No .tex file found — skipping compilation.")
            return

        # Copy neurips_2024.sty to the output dir so pdflatex can find it
        sty_src = Path(__file__).parent / "neurips_2024.sty"
        if sty_src.exists():
            shutil.copy2(sty_src, self.output_dir / "neurips_2024.sty")

        # Check for pdflatex
        if not shutil.which("pdflatex"):
            print("  pdflatex not found — skipping PDF compilation.")
            print("  You can compile manually: cd {0} && pdflatex 07_paper.tex".format(self.output_dir))
            return

        try:
            # Run pdflatex twice for cross-references
            for pass_num in (1, 2):
                print(f"  pdflatex pass {pass_num}/2 ...")
                result = subprocess.run(
                    ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "07_paper.tex"],
                    cwd=str(self.output_dir),
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                if result.returncode != 0:
                    logger.warning(f"pdflatex pass {pass_num} failed (rc={result.returncode})")
                    # Save log for debugging
                    log_file = self.output_dir / "07_paper.log"
                    if log_file.exists():
                        print(f"  pdflatex failed — see {log_file} for details.")
                    else:
                        print(f"  pdflatex failed. stderr: {result.stderr[-500:]}")
                    return

            pdf_file = self.output_dir / "07_paper.pdf"
            if pdf_file.exists():
                print(f"  PDF compiled successfully: {pdf_file}")
            else:
                print("  pdflatex ran but no PDF was produced.")
        except subprocess.TimeoutExpired:
            print("  pdflatex timed out — skipping PDF compilation.")
        except Exception as e:
            logger.warning(f"PDF compilation failed: {e}")
            print(f"  PDF compilation failed (non-fatal): {e}")

    # ─── Helpers ───────────────────────────────────────────────────────────

    def _log_step(self, num: int, title: str) -> None:
        print(f"\n{'━' * 70}")
        print(f"  Step {num}: {title}")
        print(f"{'━' * 70}")

    def _save(self, filename: str, content: str) -> None:
        path = self.output_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _save_state(self) -> None:
        state = {
            "idea": self.state.idea,
            "start_time": self.state.start_time,
            "end_time": self.state.end_time,
            "status": self.state.status,
            "total_debug_attempts": self.state.total_debug_attempts,
            "error": self.state.error,
            "stages": self.state.stage_results,
            "gpu_config": {
                "provider": self.gpu_config.provider if self.gpu_config else None,
                "host": self.gpu_config.host if self.gpu_config else None,
                "gpu_type": self.gpu_config.gpu_type if self.gpu_config else None,
            },
        }
        (self.output_dir / "pipeline_state.json").write_text(
            json.dumps(state, indent=2, default=str), encoding="utf-8"
        )
