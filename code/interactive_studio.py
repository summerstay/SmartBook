import argparse
import copy
import json
import mimetypes
import os
import signal
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import requests

from serve_smartbook import AnalysisEngine, squeeze_whitespace


STUDIO_HTML_PATH = Path("local_viewer") / "studio.html"
STUDIO_ASSET_PREFIX = "/studio-assets/"
ANALYSIS_API_PATHS = {"/api/deeper-analysis", "/report/api/deeper-analysis"}


class JobCanceledError(RuntimeError):
    pass


def build_parser():
    parser = argparse.ArgumentParser(description="Serve the SmartBook generation studio")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8767, help="Port to bind")
    parser.add_argument("--web_dir", help="Optional existing SmartBook web bundle to expose at /report/")
    parser.add_argument(
        "--client_idle_timeout_seconds",
        type=int,
        default=120,
        help="How long to wait before pruning stale browser clients that stop heartbeating",
    )
    parser.add_argument(
        "--generation_model",
        default=os.environ.get("GENERATION_MODEL", ""),
        help="Model name exposed by your inference provider",
    )
    parser.add_argument(
        "--openai_api_key",
        default=os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API", ""),
        help="API key for an OpenAI-compatible endpoint",
    )
    parser.add_argument(
        "--openai_base_url",
        default=os.environ.get("OPENAI_BASE_URL", ""),
        help="Base URL for an OpenAI-compatible endpoint",
    )
    parser.add_argument(
        "--huggingface_api_key",
        default=os.environ.get("HUGGINGFACE_API_KEY") or os.environ.get("HUGGINGFACE_API", ""),
        help="HuggingFace API key",
    )
    parser.add_argument("--niprgpt_api_key", default=os.environ.get("NIPRGPT_API_KEY") or os.environ.get("NIPRGPT_API", ""), help="NIPRGPT API key")
    parser.add_argument("--asksage_api_key", default=os.environ.get("ASKSAGE_API_KEY") or os.environ.get("ASKSAGE_API", ""), help="AskSage API key")
    parser.add_argument("--asksage_email", default=os.environ.get("ASKSAGE_EMAIL", ""), help="AskSage email")
    parser.add_argument("--use_gpu", action="store_true", help="Use CUDA where supported for local HF models")
    parser.add_argument("--max_context_chars", type=int, default=16000, help="Maximum report-context characters to send to the model")
    parser.add_argument("--max_tokens", type=int, default=700, help="Maximum new tokens to request from the model")
    return parser


def safe_tail(text, max_lines=60):
    lines = (text or "").splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    return "\n".join(lines[-max_lines:])


def safe_json_dump(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)


def safe_json_load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_document_metadata(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()

    title = lines[0].strip() if len(lines) > 0 else path.stem
    date_published = lines[2].strip() if len(lines) > 2 else ""
    url = lines[3].strip() if len(lines) > 3 else ""
    preview = squeeze_whitespace(lines[1][:320] if len(lines) > 1 else "")

    return {
        "id": path.name,
        "filename": path.name,
        "title": title,
        "date_published": date_published,
        "url": url,
        "path": str(path),
        "preview": preview,
    }


@dataclass
class ReportInfo:
    available: bool
    report_url: str = "/report/"
    web_dir: str = ""
    output_dir: str = ""
    pdf_url: str = ""
    pdf_name: str = ""
    docx_url: str = ""
    docx_name: str = ""

    def to_dict(self):
        return {
            "available": self.available,
            "report_url": self.report_url,
            "web_dir": self.web_dir,
            "output_dir": self.output_dir,
            "pdf_url": self.pdf_url,
            "pdf_name": self.pdf_name,
            "docx_url": self.docx_url,
            "docx_name": self.docx_name,
        }


class StudioManager:
    def __init__(self, args, repo_root):
        self.args = args
        self.repo_root = Path(repo_root).resolve()
        self.code_dir = self.repo_root / "code"
        self.models_dir = self.repo_root / "models"
        self.frontend_dir = self.repo_root / "frontend"
        self.input_root = self.repo_root / "input"
        self.work_root = self.repo_root / "output" / "_interactive_studio"
        self.staged_input_dir = self.work_root / "input"
        self.logs_dir = self.work_root / "logs"
        self.report_root_dir = self.work_root / "report"
        self.report_tmp_dir = self.report_root_dir / "tmp"
        self.current_report_root_dir = None
        self.current_report_web_dir = None
        self._session_lock = threading.Lock()
        self._progress_lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._question_data = None
        self._current_input_dir = None
        self._selected_documents = []
        self._dates_label = ""
        self._min_cluster = 3
        self._analyst_role = ""
        self._analyst_focus = ""
        self._last_outline_warning = ""
        self._cluster_method = "emergent"
        self._question_method = "emergent"
        self._job_sequence = 0
        self._progress = self._empty_progress()
        self._cancel_event = threading.Event()
        self._active_process = None
        self._active_process_label = ""
        self._client_last_seen = {}
        self._client_seen_once = False
        self._shutdown_requested = False

        initial_web_dir = Path(args.web_dir).resolve() if args.web_dir else None
        if initial_web_dir and (initial_web_dir / "index.html").is_file():
            self.current_report_web_dir = initial_web_dir
            self.current_report_root_dir = initial_web_dir.parent

    @contextmanager
    def exclusive_session(self):
        if not self._session_lock.acquire(blocking=False):
            raise RuntimeError("Another SmartBook generation task is already running.")
        try:
            yield
        finally:
            self._session_lock.release()

    def _empty_progress(self):
        return {
            "job_id": 0,
            "active": False,
            "phase": "",
            "phase_label": "",
            "status": "idle",
            "percent": 0,
            "current_step": 0,
            "total_steps": 0,
            "stage": "",
            "message": "",
            "error": "",
            "result": None,
        }

    def progress_payload(self):
        with self._progress_lock:
            return copy.deepcopy(self._progress)

    def _update_progress(self, **updates):
        with self._progress_lock:
            self._progress.update(updates)

    def _set_step_progress(self, phase, phase_label, step_number, total_steps, stage, message):
        percent = min(95, int(((step_number - 1) / max(total_steps, 1)) * 100))
        self._update_progress(
            phase=phase,
            phase_label=phase_label,
            status="running",
            percent=percent,
            current_step=step_number,
            total_steps=total_steps,
            stage=stage,
            message=message,
            error="",
        )

    def _raise_if_canceled(self):
        if self._cancel_event.is_set():
            raise JobCanceledError("Generation stopped by user.")

    def _set_active_process(self, process, label):
        with self._process_lock:
            self._active_process = process
            self._active_process_label = label

    def _clear_active_process(self, process):
        with self._process_lock:
            if self._active_process is process:
                self._active_process = None
                self._active_process_label = ""

    def _terminate_process_tree(self, pid):
        if not pid:
            return

        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                check=False,
            )
            return

        try:
            os.killpg(os.getpgid(pid), signal.SIGTERM)
        except ProcessLookupError:
            return

    def _prune_clients_locked(self, now=None):
        if now is None:
            now = time.time()
        timeout = max(1, int(self.args.client_idle_timeout_seconds))
        expired = [
            client_id
            for client_id, last_seen in self._client_last_seen.items()
            if now - last_seen > timeout
        ]
        for client_id in expired:
            self._client_last_seen.pop(client_id, None)

    def register_client(self, client_id):
        client_id = squeeze_whitespace(client_id)
        if not client_id:
            raise RuntimeError("A client id is required.")

        now = time.time()
        with self._client_lock:
            self._prune_clients_locked(now)
            self._client_last_seen[client_id] = now
            self._client_seen_once = True
            self._shutdown_requested = False

        return {"client_id": client_id, "active_clients": self.active_client_count()}

    def heartbeat_client(self, client_id):
        client_id = squeeze_whitespace(client_id)
        if not client_id:
            raise RuntimeError("A client id is required.")

        now = time.time()
        with self._client_lock:
            self._prune_clients_locked(now)
            if client_id in self._client_last_seen:
                self._client_last_seen[client_id] = now
            else:
                self._client_last_seen[client_id] = now
                self._client_seen_once = True
            self._shutdown_requested = False

        return {"client_id": client_id, "active_clients": self.active_client_count()}

    def release_client(self, client_id):
        client_id = squeeze_whitespace(client_id)
        if not client_id:
            return {"active_clients": self.active_client_count()}

        with self._client_lock:
            self._client_last_seen.pop(client_id, None)
            self._prune_clients_locked()
            self._shutdown_requested = self._client_seen_once and not self._client_last_seen

        return {"client_id": client_id, "active_clients": self.active_client_count()}

    def active_client_count(self):
        with self._client_lock:
            self._prune_clients_locked()
            return len(self._client_last_seen)

    def should_auto_shutdown(self):
        with self._client_lock:
            self._prune_clients_locked()
            return self._shutdown_requested and self._client_seen_once and not self._client_last_seen

    def _run_background_job(self, job_id, phase, phase_label, target, args, success_message):
        try:
            result = target(*args)
        except JobCanceledError as exc:
            self._update_progress(
                active=False,
                phase=phase,
                phase_label=phase_label,
                status="stopped",
                stage="Stopped",
                message=str(exc),
                error="",
                result=None,
            )
            return
        except Exception as exc:
            self._update_progress(
                active=False,
                phase=phase,
                phase_label=phase_label,
                status="failed",
                error=str(exc),
                message=str(exc),
                stage="Failed",
            )
            return

        self._update_progress(
            active=False,
            phase=phase,
            phase_label=phase_label,
            status="completed",
            percent=100,
            current_step=self._progress.get("total_steps", 0),
            stage="Complete",
            message=success_message,
            error="",
            result=result,
        )

    def _start_background_job(self, phase, phase_label, target, *args):
        with self._progress_lock:
            if self._progress.get("active"):
                raise RuntimeError("Another SmartBook generation task is already running.")
            self._job_sequence += 1
            job_id = self._job_sequence
            self._progress = {
                "job_id": job_id,
                "active": True,
                "phase": phase,
                "phase_label": phase_label,
                "status": "running",
                "percent": 0,
                "current_step": 0,
                "total_steps": 0,
                "stage": "Queued",
                "message": f"{phase_label} queued.",
                "error": "",
                "result": None,
            }
            self._cancel_event.clear()
            self._active_process = None
            self._active_process_label = ""

        success_message = "Topics and questions are ready to edit." if phase == "outline" else "SmartBook generated successfully."
        worker = threading.Thread(
            target=self._run_background_job,
            args=(job_id, phase, phase_label, target, args, success_message),
            daemon=True,
        )
        worker.start()
        return {"job_id": job_id}

    def _cluster_sort_key(self, item):
        key = item[0] if isinstance(item, tuple) else item
        key = str(key)
        if key.isdigit():
            return (0, int(key))
        if key.startswith("ref_") and key[4:].isdigit():
            return (1, int(key[4:]))
        return (2, key)

    def discover_datasets(self):
        if not self.input_root.is_dir():
            return []

        datasets = []
        for candidate in self.input_root.rglob("*"):
            if not candidate.is_dir():
                continue
            txt_files = [path for path in candidate.iterdir() if path.is_file() and path.suffix.lower() == ".txt"]
            if not txt_files:
                continue
            datasets.append(
                {
                    "label": str(candidate.relative_to(self.repo_root)),
                    "path": str(candidate),
                    "count": len(
                        [
                            path
                            for path in txt_files
                            if "reference_document" not in path.name and "input_questions" not in path.name
                        ]
                    ),
                }
            )

        datasets.sort(key=lambda item: item["label"].lower())
        return datasets

    def default_input_dir(self):
        preferred = self.repo_root / "input" / "demo" / "ukraine"
        if preferred.is_dir():
            return preferred

        datasets = self.discover_datasets()
        if datasets:
            return Path(datasets[0]["path"])
        return None

    def resolve_input_dir(self, raw_path):
        if raw_path:
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = self.repo_root / candidate
        else:
            candidate = self.default_input_dir()
            if candidate is None:
                raise FileNotFoundError("No input dataset directory was found. Enter a valid input directory path.")

        candidate = candidate.resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"Input directory not found: {candidate}")
        return candidate

    def list_documents(self, raw_path):
        input_dir = self.resolve_input_dir(raw_path)
        documents = []
        for path in sorted(input_dir.glob("*.txt"), key=lambda item: item.name.lower()):
            if "reference_document" in path.name or "input_questions" in path.name:
                continue
            documents.append(read_document_metadata(path))

        if not documents:
            raise RuntimeError(f"No selectable .txt documents were found in {input_dir}")

        return {
            "input_dir": str(input_dir),
            "documents": documents,
        }

    def _reset_workspace(self):
        if self.work_root.exists():
            shutil.rmtree(self.work_root)
        self.staged_input_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.report_tmp_dir.mkdir(parents=True, exist_ok=True)

    def _clear_report_outputs(self):
        if self.report_tmp_dir.exists():
            for pattern in (
                "output_claims_*.json",
                "output_claims_intermediary_*.json",
                "output_summaries_*.json",
                "output_summaries_intermediate_*.json",
                "vbcfg.json",
            ):
                for path in self.report_tmp_dir.glob(pattern):
                    path.unlink(missing_ok=True)

            pages_dir = self.report_tmp_dir / "pages"
            if pages_dir.exists():
                shutil.rmtree(pages_dir)

        web_dir = self.work_root / "report" / "web"
        if web_dir.exists():
            shutil.rmtree(web_dir)

        if self.report_root_dir.exists():
            for pattern in ("smartbook_*.pdf", "smartbook_*.docx"):
                for path in self.report_root_dir.glob(pattern):
                    path.unlink(missing_ok=True)

    def _provider_args(self):
        args = [
            "--openai_api_key",
            self.args.openai_api_key,
            "--openai_base_url",
            self.args.openai_base_url,
            "--huggingface_api_key",
            self.args.huggingface_api_key,
            "--niprgpt_api_key",
            self.args.niprgpt_api_key,
            "--asksage_api_key",
            self.args.asksage_api_key,
            "--asksage_email",
            self.args.asksage_email,
        ]
        if self.args.generation_model:
            args.extend(["--generation_model_path", self.args.generation_model])
        return args

    def _use_gpu_flag(self):
        return ["--use_gpu"] if self.args.use_gpu else []

    def _subprocess_env(self, source_input_dir):
        env = os.environ.copy()
        env["LOCAL_INPUT_DIR"] = str(source_input_dir)
        env.setdefault("TRANSFORMERS_NO_TF", "1")
        env.setdefault("USE_TF", "0")
        env.setdefault("PYTHONUTF8", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        return env

    def _run_step(self, label, command, env):
        slug = label.lower().replace(" ", "_")
        log_path = self.logs_dir / f"{slug}.log"
        self._raise_if_canceled()

        header = ["COMMAND:", " ".join(command), "", "OUTPUT:", ""]
        log_path.write_text("\n".join(header), encoding="utf-8")

        popen_kwargs = {
            "cwd": str(self.repo_root),
            "env": env,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }

        if os.name != "nt":
            popen_kwargs["preexec_fn"] = os.setsid

        with open(log_path, "a", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                command,
                stdout=log_handle,
                stderr=log_handle,
                **popen_kwargs,
            )
            self._set_active_process(process, label)
            try:
                while True:
                    return_code = process.poll()
                    if return_code is not None:
                        break

                    if self._cancel_event.is_set():
                        self._terminate_process_tree(process.pid)
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                        raise JobCanceledError(f"{label} stopped by user.")

                    time.sleep(0.5)
            finally:
                self._clear_active_process(process)

        if process.returncode != 0:
            if self._cancel_event.is_set():
                raise JobCanceledError(f"{label} stopped by user.")
            raise RuntimeError(f"{label} failed.\n\n{safe_tail(log_path.read_text(encoding='utf-8'))}")

    def _clusters_output_path(self):
        return self.report_tmp_dir / f"output_clusters_{self._cluster_method}.json"

    def _load_clusters_output(self):
        clusters_path = self._clusters_output_path()
        if not clusters_path.is_file():
            return {}
        return safe_json_load(clusters_path)

    def _question_output_path(self):
        return self.report_tmp_dir / f"output_questions_{self._cluster_method}_{self._question_method}.json"

    def _normalize_analyst_profile(self, analyst_role, analyst_focus, require=False):
        role = squeeze_whitespace(str(analyst_role or ""))
        focus = squeeze_whitespace(str(analyst_focus or ""))
        if require and not role:
            raise RuntimeError("Describe the analyst's role before generating topics and questions.")
        if require and not focus:
            raise RuntimeError("Describe the analyst's area of focus before generating topics and questions.")
        return role, focus

    def analyst_profile(self):
        return {
            "analyst_role": self._analyst_role,
            "analyst_focus": self._analyst_focus,
        }

    def _stage_documents(self, input_dir, selected_documents):
        available = {path.name: path for path in input_dir.glob("*.txt")}
        missing = [name for name in selected_documents if name not in available]
        if missing:
            missing_text = ", ".join(missing[:5])
            raise FileNotFoundError(f"Selected documents were not found in {input_dir}: {missing_text}")

        for name in selected_documents:
            shutil.copy2(available[name], self.staged_input_dir / name)

    def _build_outline(self, question_data):
        outline = []
        for cluster_id, cluster in sorted(question_data.items(), key=self._cluster_sort_key):
            documents = []
            for article in cluster.get("cluster_articles", []):
                documents.append(
                    {
                        "id": article.get("id", ""),
                        "title": article.get("title", article.get("id", "")),
                        "date_published": article.get("datePublished", ""),
                        "url": article.get("url", ""),
                    }
                )

            outline.append(
                {
                    "cluster_id": str(cluster_id),
                    "cluster_headline": cluster.get("cluster_headline", ""),
                    "questions": list(cluster.get("picked_questions", [])),
                    "article_count": len(documents),
                    "documents": documents,
                }
            )
        return outline

    def _apply_outline_edits(self, outline):
        if self._question_data is None:
            raise RuntimeError("Generate topics and questions before building the report.")
        if not isinstance(outline, list) or not outline:
            raise RuntimeError("An edited outline is required.")

        edited = copy.deepcopy(self._question_data)
        submitted_ids = set()

        for item in outline:
            cluster_id = str(item.get("cluster_id", "")).strip()
            if cluster_id not in edited:
                raise RuntimeError(f"Unknown topic id: {cluster_id}")

            headline = squeeze_whitespace(item.get("cluster_headline", ""))
            raw_questions = item.get("questions", [])
            if isinstance(raw_questions, str):
                raw_questions = raw_questions.splitlines()

            questions = []
            for question in raw_questions:
                cleaned = squeeze_whitespace(str(question))
                if cleaned:
                    questions.append(cleaned)

            if not headline:
                raise RuntimeError("Every topic needs a non-empty title before answer generation.")
            if not questions:
                raise RuntimeError(f"Topic '{headline}' must include at least one question.")

            edited[cluster_id]["cluster_headline"] = headline
            edited[cluster_id]["picked_questions"] = questions
            if "unique_questions" in edited[cluster_id]:
                edited[cluster_id]["unique_questions"] = list(questions)

            submitted_ids.add(cluster_id)

        missing_ids = set(edited.keys()) - submitted_ids
        if missing_ids:
            raise RuntimeError("The edited outline is incomplete. Reload the page and try again.")

        return edited

    def _latest_artifact(self, suffix):
        if not self.current_report_root_dir or not self.current_report_root_dir.exists():
            return None
        candidates = list(self.current_report_root_dir.glob(f"*{suffix}"))
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    def current_report_info(self):
        if not self.current_report_web_dir or not (self.current_report_web_dir / "index.html").is_file():
            return ReportInfo(available=False).to_dict()

        pdf_path = self._latest_artifact(".pdf")
        docx_path = self._latest_artifact(".docx")

        return ReportInfo(
            available=True,
            report_url="/report/",
            web_dir=str(self.current_report_web_dir),
            output_dir=str(self.current_report_root_dir),
            pdf_url=f"/artifacts/{pdf_path.name}" if pdf_path else "",
            pdf_name=pdf_path.name if pdf_path else "",
            docx_url=f"/artifacts/{docx_path.name}" if docx_path else "",
            docx_name=docx_path.name if docx_path else "",
        ).to_dict()

    def bootstrap_payload(self):
        session = None
        if self._current_input_dir is not None or self._analyst_role or self._analyst_focus:
            session = {
                "input_dir": str(self._current_input_dir) if self._current_input_dir is not None else "",
                "selected_documents": list(self._selected_documents),
                "dates_label": self._dates_label,
                "min_cluster": self._min_cluster,
                "analyst_role": self._analyst_role,
                "analyst_focus": self._analyst_focus,
                "outline": self._build_outline(self._question_data) if self._question_data else [],
                "warning": self._last_outline_warning,
            }

        default_input_dir = self.default_input_dir()

        return {
            "datasets": self.discover_datasets(),
            "default_input_dir": str(default_input_dir) if default_input_dir else "",
            "session": session,
            "report": self.current_report_info(),
        }

    def stop_active_job(self):
        progress = self.progress_payload()
        if not progress.get("active"):
            return progress

        self._cancel_event.set()
        self._update_progress(
            status="canceling",
            stage="Stopping",
            message="Stopping the current generation task...",
            error="",
        )

        with self._process_lock:
            process = self._active_process

        if process and process.poll() is None:
            self._terminate_process_tree(process.pid)

        return self.progress_payload()

    def start_generate_outline(self, raw_input_dir, selected_documents, dates_label, min_cluster, analyst_role, analyst_focus):
        return self._start_background_job(
            "outline",
            "Generating topics and questions",
            self.generate_outline,
            raw_input_dir,
            selected_documents,
            dates_label,
            min_cluster,
            analyst_role,
            analyst_focus,
        )

    def start_generate_report(self, outline, dates_label, analyst_role, analyst_focus):
        return self._start_background_job(
            "report",
            "Generating answers and building the report",
            self.generate_report,
            outline,
            dates_label,
            analyst_role,
            analyst_focus,
        )

    def generate_outline(self, raw_input_dir, selected_documents, dates_label, min_cluster, analyst_role, analyst_focus):
        with self.exclusive_session():
            total_steps = 3
            self._update_progress(
                phase="outline",
                phase_label="Generating topics and questions",
                status="running",
                percent=0,
                current_step=0,
                total_steps=total_steps,
                stage="Preparing documents",
                message="Validating the selected source documents.",
                error="",
            )
            self._raise_if_canceled()
            document_listing = self.list_documents(raw_input_dir)
            input_dir = Path(document_listing["input_dir"])
            available_ids = {item["id"] for item in document_listing["documents"]}

            if not selected_documents:
                raise RuntimeError("Select at least two source documents.")
            selected_documents = [str(item) for item in selected_documents]
            missing = [item for item in selected_documents if item not in available_ids]
            if missing:
                raise RuntimeError(f"Some selected documents are no longer available: {', '.join(missing[:5])}")
            if len(selected_documents) < 2:
                raise RuntimeError("Select at least two source documents so SmartBook can form cross-document topics.")

            analyst_role, analyst_focus = self._normalize_analyst_profile(analyst_role, analyst_focus, require=True)
            self._analyst_role = analyst_role
            self._analyst_focus = analyst_focus

            requested_min_cluster = max(1, int(min_cluster or 3))
            effective_min_cluster = min(requested_min_cluster, len(selected_documents))
            starting_min_cluster = effective_min_cluster
            used_min_cluster = effective_min_cluster
            outline_warning = ""
            self._question_data = None
            self._current_input_dir = input_dir
            self._selected_documents = list(selected_documents)
            self._dates_label = squeeze_whitespace(dates_label) or input_dir.name
            self._min_cluster = effective_min_cluster
            self._last_outline_warning = ""

            self._reset_workspace()
            self._stage_documents(input_dir, selected_documents)
            self._raise_if_canceled()
            env = self._subprocess_env(input_dir)

            cluster_cmd = [
                sys.executable,
                str(self.code_dir / "clustering_run.py"),
                "--cluster_method",
                self._cluster_method,
                "--input_dir",
                str(self.staged_input_dir),
                "--output_dir",
                str(self.report_tmp_dir),
            ]
            headline_cmd = [
                sys.executable,
                str(self.code_dir / "headline_run.py"),
                "--cluster_method",
                self._cluster_method,
                "--output_dir",
                str(self.report_tmp_dir),
                "--headline_model_path",
                str(self.models_dir / "bart_headline_generator"),
            ] + self._use_gpu_flag()
            question_cmd = [
                sys.executable,
                str(self.code_dir / "question_generation_run.py"),
                "--cluster_method",
                self._cluster_method,
                "--question_method",
                self._question_method,
                "--input_phrases",
                "",
                "--input_questions",
                "",
                "--expand_question_model_path",
                str(self.models_dir / "t5-base-canard"),
                "--duplicate_question_model_path",
                str(self.models_dir / "quora-roberta-base"),
                "--input_dir",
                str(self.report_tmp_dir),
                "--output_dir",
                str(self.report_tmp_dir),
                "--analyst_role",
                analyst_role,
                "--analyst_focus",
                analyst_focus,
            ] + self._provider_args() + self._use_gpu_flag()

            self._set_step_progress(
                "outline",
                "Generating topics and questions",
                1,
                total_steps,
                "Clustering articles",
                f"Grouping the selected documents into draft topics with minimum cluster size {used_min_cluster}.",
            )
            while True:
                self._raise_if_canceled()
                current_cluster_cmd = cluster_cmd + ["--min_cluster", str(used_min_cluster)]
                self._run_step("Clustering", current_cluster_cmd, env)
                clusters = self._load_clusters_output()
                if clusters:
                    break
                if used_min_cluster <= 1:
                    raise RuntimeError(
                        "No topics could be generated from the selected documents, even after lowering the minimum cluster size to 1. Try selecting more documents."
                    )

                next_min_cluster = used_min_cluster - 1
                if requested_min_cluster != starting_min_cluster:
                    outline_warning = (
                        f"Warning: no topics survived the requested minimum cluster size of {requested_min_cluster} "
                        f"(capped to {starting_min_cluster} for the selected document count), so SmartBook "
                        f"automatically lowered it to {next_min_cluster}."
                    )
                else:
                    outline_warning = (
                        f"Warning: no topics survived the requested minimum cluster size of {starting_min_cluster}, "
                        f"so SmartBook automatically lowered it to {next_min_cluster}."
                    )
                used_min_cluster = next_min_cluster
                self._update_progress(
                    percent=10,
                    stage="Adjusting cluster size",
                    message=(
                        f"No topics were found with minimum cluster size {used_min_cluster + 1}. "
                        f"Retrying with {used_min_cluster}."
                    ),
                )

            self._set_step_progress(
                "outline",
                "Generating topics and questions",
                2,
                total_steps,
                "Generating topic titles",
                "Creating draft topic names for each cluster.",
            )
            self._run_step("Headline Generation", headline_cmd, env)
            self._set_step_progress(
                "outline",
                "Generating topics and questions",
                3,
                total_steps,
                "Generating questions",
                "Drafting strategic questions for each generated topic using the analyst's role and focus.",
            )
            self._run_step("Question Generation", question_cmd, env)

            question_path = self._question_output_path()
            if not question_path.is_file():
                raise RuntimeError("Topics and questions were not generated. Check the studio logs for details.")

            question_data = safe_json_load(question_path)
            outline = self._build_outline(question_data)
            if not outline:
                raise RuntimeError(
                    "No topics were generated with the current document selection. Try selecting more documents or lowering the minimum cluster size."
                )

            self._question_data = question_data
            self._current_input_dir = input_dir
            self._selected_documents = list(selected_documents)
            self._dates_label = squeeze_whitespace(dates_label) or input_dir.name
            self._min_cluster = used_min_cluster
            self._last_outline_warning = outline_warning

            return {
                "input_dir": str(input_dir),
                "selected_documents": list(selected_documents),
                "dates_label": self._dates_label,
                "min_cluster": self._min_cluster,
                "analyst_role": self._analyst_role,
                "analyst_focus": self._analyst_focus,
                "outline": outline,
                "warning": outline_warning,
                "report": self.current_report_info(),
            }

    def generate_report(self, outline, dates_label, analyst_role, analyst_focus):
        with self.exclusive_session():
            total_steps = 4
            self._update_progress(
                phase="report",
                phase_label="Generating answers and building the report",
                status="running",
                percent=0,
                current_step=0,
                total_steps=total_steps,
                stage="Preparing edited outline",
                message="Saving the edited topics, questions, and analyst focus.",
                error="",
            )
            self._raise_if_canceled()
            analyst_role = squeeze_whitespace(analyst_role) or self._analyst_role
            analyst_focus = squeeze_whitespace(analyst_focus) or self._analyst_focus
            analyst_role, analyst_focus = self._normalize_analyst_profile(analyst_role, analyst_focus, require=True)
            self._analyst_role = analyst_role
            self._analyst_focus = analyst_focus
            edited_question_data = self._apply_outline_edits(outline)
            self._clear_report_outputs()

            question_path = self._question_output_path()
            safe_json_dump(question_path, edited_question_data)
            self._question_data = edited_question_data
            if dates_label is not None:
                cleaned_label = squeeze_whitespace(dates_label)
                if cleaned_label:
                    self._dates_label = cleaned_label

            self._raise_if_canceled()
            env = self._subprocess_env(self._current_input_dir or self.staged_input_dir)

            claim_cmd = [
                sys.executable,
                str(self.code_dir / "claim_extraction_run.py"),
                "--cluster_method",
                self._cluster_method,
                "--question_method",
                self._question_method,
                "--input_dir",
                str(self.report_tmp_dir),
                "--output_dir",
                str(self.report_tmp_dir),
                "--claim_model_path",
                str(self.models_dir / "qa_nq"),
                "--verification_model_path",
                str(self.models_dir / "tanda_roberta_large_asnq_wikiqa"),
            ] + self._use_gpu_flag()
            summary_cmd = [
                sys.executable,
                str(self.code_dir / "summarization_run.py"),
                "--cluster_method",
                self._cluster_method,
                "--question_method",
                self._question_method,
                "--input_dir",
                str(self.report_tmp_dir),
                "--output_dir",
                str(self.report_tmp_dir),
                "--analyst_role",
                analyst_role,
                "--analyst_focus",
                analyst_focus,
            ] + self._provider_args() + self._use_gpu_flag()
            frontend_cmd = [
                sys.executable,
                str(self.code_dir / "run_frontend.py"),
                "--cluster_method",
                self._cluster_method,
                "--question_method",
                self._question_method,
                "--smartbook_output_dir",
                str(self.report_root_dir),
                "--tmp_output_dir",
                str(self.report_tmp_dir),
                "--date_groupings",
                self._dates_label or (self._current_input_dir.name if self._current_input_dir else "SmartBook"),
                "--analyst_role",
                analyst_role,
                "--analyst_focus",
                analyst_focus,
            ]
            publish_cmd = [
                sys.executable,
                str(self.code_dir / "publish_local_frontend.py"),
                "--frontend_dir",
                str(self.frontend_dir),
                "--tmp_output_dir",
                str(self.report_tmp_dir),
                "--output_dir",
                str(self.work_root / "report" / "web"),
            ]

            self._set_step_progress(
                "report",
                "Generating answers and building the report",
                1,
                total_steps,
                "Claim extraction",
                "Extracting answer evidence from the selected documents.",
            )
            self._run_step("Claim Extraction", claim_cmd, env)
            self._set_step_progress(
                "report",
                "Generating answers and building the report",
                2,
                total_steps,
                "Summarization",
                "Writing grounded answers from the extracted evidence with emphasis on the analyst's priorities.",
            )
            self._run_step("Summarization", summary_cmd, env)
            self._set_step_progress(
                "report",
                "Generating answers and building the report",
                3,
                total_steps,
                "Frontend rendering",
                "Rendering the SmartBook pages and table of contents.",
            )
            self._run_step("Frontend Rendering", frontend_cmd, env)
            self._set_step_progress(
                "report",
                "Generating answers and building the report",
                4,
                total_steps,
                "Publishing viewer",
                "Publishing the browser bundle and final artifacts.",
            )
            self._run_step("Frontend Publish", publish_cmd, env)

            new_web_dir = (self.work_root / "report" / "web").resolve()
            if not (new_web_dir / "index.html").is_file():
                raise RuntimeError("The SmartBook viewer bundle was not published correctly.")

            self.current_report_web_dir = new_web_dir
            self.current_report_root_dir = self.report_root_dir

            return {
                "outline": self._build_outline(self._question_data),
                "report": self.current_report_info(),
            }


class StudioRequestHandler(SimpleHTTPRequestHandler):
    server_version = "SmartBookStudio/1.0"

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path

        if path == "/api/studio/bootstrap":
            self._send_json(200, self.server.studio_manager.bootstrap_payload())
            return

        if path == "/api/studio/progress":
            self._send_json(200, self.server.studio_manager.progress_payload())
            return

        if path in {"/", "/studio", "/studio/"}:
            self._serve_file(self.server.studio_html_path, self.server.studio_html_path.parent)
            return

        if path.startswith(STUDIO_ASSET_PREFIX):
            relative = path[len(STUDIO_ASSET_PREFIX):]
            self._serve_file(self.server.studio_asset_dir / relative, self.server.studio_asset_dir)
            return

        if path == "/report":
            self._redirect("/report/")
            return

        if path.startswith("/artifacts/"):
            report_dir = self.server.studio_manager.current_report_root_dir
            if not report_dir or not report_dir.exists():
                self.send_error(404, "No generated report artifacts are available.")
                return
            relative = path[len("/artifacts/"):]
            self._serve_file(report_dir / relative, report_dir)
            return

        if path.startswith("/report/"):
            report_web_dir = self.server.studio_manager.current_report_web_dir
            if not report_web_dir:
                self.send_error(404, "No report has been generated yet.")
                return
            relative = path[len("/report/"):]
            self._serve_file(report_web_dir / (relative or "index.html"), report_web_dir)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        path = urlsplit(self.path).path

        if path in ANALYSIS_API_PATHS:
            self._handle_deeper_analysis()
            return

        if path == "/api/studio/documents":
            payload = self._read_json_body()
            input_dir = payload.get("input_dir", "")
            try:
                result = self.server.studio_manager.list_documents(input_dir)
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, result)
            return

        if path == "/api/studio/generate-outline":
            payload = self._read_json_body()
            try:
                result = self.server.studio_manager.start_generate_outline(
                    payload.get("input_dir", ""),
                    payload.get("selected_documents", []),
                    payload.get("dates_label", ""),
                    payload.get("min_cluster", 3),
                    payload.get("analyst_role", ""),
                    payload.get("analyst_focus", ""),
                )
            except FileNotFoundError as exc:
                self._send_json(404, {"error": str(exc)})
                return
            except RuntimeError as exc:
                status = 409 if "already running" in str(exc).lower() else 400
                self._send_json(status, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"error": f"Topic generation failed: {exc}"})
                return
            self._send_json(200, result)
            return

        if path == "/api/studio/generate-report":
            payload = self._read_json_body()
            try:
                result = self.server.studio_manager.start_generate_report(
                    payload.get("outline", []),
                    payload.get("dates_label", ""),
                    payload.get("analyst_role", ""),
                    payload.get("analyst_focus", ""),
                )
            except RuntimeError as exc:
                status = 409 if "already running" in str(exc).lower() else 400
                self._send_json(status, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(500, {"error": f"Report generation failed: {exc}"})
                return
            self._send_json(200, result)
            return

        if path == "/api/studio/register-client":
            payload = self._read_json_body()
            try:
                result = self.server.studio_manager.register_client(payload.get("client_id", ""))
            except RuntimeError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, result)
            return

        if path == "/api/studio/heartbeat":
            payload = self._read_json_body()
            try:
                result = self.server.studio_manager.heartbeat_client(payload.get("client_id", ""))
            except RuntimeError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, result)
            return

        if path == "/api/studio/release-client":
            payload = self._read_json_body()
            result = self.server.studio_manager.release_client(payload.get("client_id", ""))
            self._send_json(200, result)
            return

        if path == "/api/studio/stop":
            try:
                result = self.server.studio_manager.stop_active_job()
            except RuntimeError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, result)
            return

        self.send_error(404, "Not found")

    def _redirect(self, location):
        self.send_response(302)
        self.send_header("Location", location)
        self.end_headers()

    def _read_json_body(self):
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc

        try:
            raw_body = self.rfile.read(content_length)
            return json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid JSON.") from exc

    def _handle_deeper_analysis(self):
        try:
            payload = self._read_json_body()
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
            return

        question = squeeze_whitespace(payload.get("question", ""))
        context = payload.get("context", "")
        report_title = payload.get("report_title", "")
        cluster_title = payload.get("cluster_title", "")
        page_title = payload.get("page_title", "")

        if not question:
            self._send_json(400, {"error": "A question is required."})
            return
        if not squeeze_whitespace(context):
            self._send_json(400, {"error": "Report context is required."})
            return

        try:
            analyst_profile = self.server.studio_manager.analyst_profile()
            result = self.server.analysis_engine.answer(
                question,
                report_title,
                cluster_title,
                page_title,
                context,
                analyst_profile.get("analyst_role", ""),
                analyst_profile.get("analyst_focus", ""),
            )
        except RuntimeError as exc:
            self._send_json(503, {"error": str(exc)})
            return
        except requests.RequestException as exc:
            self._send_json(502, {"error": f"Upstream analysis request failed: {exc}"})
            return
        except Exception as exc:
            self._send_json(500, {"error": f"Deeper analysis failed: {exc}"})
            return

        self._send_json(200, result)

    def _send_json(self, status_code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, target_path, base_dir):
        target_path = Path(target_path)
        base_dir = Path(base_dir)

        try:
            resolved_base = base_dir.resolve()
            resolved_target = target_path.resolve()
        except FileNotFoundError:
            self.send_error(404, "Not found")
            return

        if os.path.commonpath([str(resolved_base), str(resolved_target)]) != str(resolved_base):
            self.send_error(403, "Forbidden")
            return

        if resolved_target.is_dir():
            resolved_target = resolved_target / "index.html"

        if not resolved_target.is_file():
            self.send_error(404, "Not found")
            return

        content_type, encoding = mimetypes.guess_type(str(resolved_target))
        if not content_type:
            content_type = "application/octet-stream"

        with open(resolved_target, "rb") as handle:
            body = handle.read()

        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if encoding:
            self.send_header("Content-Encoding", encoding)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def monitor_for_idle_shutdown(httpd):
    studio_manager = httpd.studio_manager
    while True:
        time.sleep(2)
        if not studio_manager.should_auto_shutdown():
            continue

        print(
            "No active browser clients remain. Stopping any active generation task and shutting down the studio."
        )
        try:
            studio_manager.stop_active_job()
        except Exception:
            pass

        threading.Thread(target=httpd.shutdown, daemon=True).start()
        break


def main():
    parser = build_parser()
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    if args.web_dir:
        args.web_dir = os.path.abspath(args.web_dir)
        if not os.path.isdir(args.web_dir):
            raise FileNotFoundError(f"Web directory not found: {args.web_dir}")

    studio_html_path = (repo_root / STUDIO_HTML_PATH).resolve()
    if not studio_html_path.is_file():
        raise FileNotFoundError(f"Studio UI file not found: {studio_html_path}")

    httpd = ThreadingHTTPServer((args.host, args.port), StudioRequestHandler)
    httpd.analysis_engine = AnalysisEngine(args)
    httpd.studio_manager = StudioManager(args, repo_root)
    httpd.studio_html_path = studio_html_path
    httpd.studio_asset_dir = studio_html_path.parent
    threading.Thread(target=monitor_for_idle_shutdown, args=(httpd,), daemon=True).start()

    print(f"Studio URL: http://{args.host}:{args.port}/")
    if httpd.studio_manager.current_report_web_dir:
        print(f"Report URL: http://{args.host}:{args.port}/report/")
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
