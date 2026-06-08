import argparse
import json
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import requests

from openai_compat import build_openai_client, describe_openai_endpoint, has_openai_compat

try:
    from asksageclient import AskSageClient
except ImportError:
    AskSageClient = None


PRESET_ASSUMPTIONS = "What assumptions does this report make?"
PRESET_CERTAINTY = "What can we be sure of and what is still uncertain?"
PRESET_SYSTEMS = "What is the broader situation and systems that caused this?"
PRESET_MISLEADING = "What could cause this report section to have incorrect information or be misleading?"
PRESET_NEAR_FUTURE = "What can we infer about the near future, based on this report section?"


def build_parser():
    parser = argparse.ArgumentParser(description="Serve a generated SmartBook with a deeper-analysis API")
    parser.add_argument("--web_dir", required=True, help="Path to the published SmartBook web directory")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8767, help="Port to bind")
    parser.add_argument("--generation_model", default=os.environ.get("GENERATION_MODEL", ""), help="Model name exposed by your inference provider")
    parser.add_argument("--openai_api_key", default=os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API", ""), help="API key for an OpenAI-compatible endpoint")
    parser.add_argument("--openai_base_url", default=os.environ.get("OPENAI_BASE_URL", ""), help="Base URL for an OpenAI-compatible endpoint")
    parser.add_argument("--huggingface_api_key", default=os.environ.get("HUGGINGFACE_API_KEY") or os.environ.get("HUGGINGFACE_API", ""), help="HuggingFace API key")
    parser.add_argument("--niprgpt_api_key", default=os.environ.get("NIPRGPT_API_KEY") or os.environ.get("NIPRGPT_API", ""), help="NIPRGPT API key")
    parser.add_argument("--asksage_api_key", default=os.environ.get("ASKSAGE_API_KEY") or os.environ.get("ASKSAGE_API", ""), help="AskSage API key")
    parser.add_argument("--asksage_email", default=os.environ.get("ASKSAGE_EMAIL", ""), help="AskSage email")
    parser.add_argument("--use_gpu", action="store_true", help="Use CUDA where supported for local HF models")
    parser.add_argument("--max_context_chars", type=int, default=16000, help="Maximum report-context characters to send to the model")
    parser.add_argument("--max_tokens", type=int, default=700, help="Maximum new tokens to request from the model")
    return parser


def squeeze_whitespace(text):
    return "\n".join(line.rstrip() for line in (text or "").strip().splitlines())


def limit_context(text, max_chars):
    compact = squeeze_whitespace(text)
    if len(compact) <= max_chars:
        return compact, False
    return compact[:max_chars].rstrip() + "\n\n[Context truncated for length.]", True


def build_analysis_prompt(question, report_title, cluster_title, page_title, context, analyst_role="", analyst_focus=""):
    prompt = [
        "You are a careful strategic analyst working only from the provided SmartBook report section.",
        "Use only the supplied report context. Do not introduce outside facts.",
        "When the report directly supports a point, state it clearly.",
        "When something is missing, uncertain, or inferred, label it explicitly as uncertainty or inference.",
        "Answer in Markdown using short paragraphs and flat bullets only when they add clarity.",
    ]

    analyst_role = squeeze_whitespace(analyst_role)
    analyst_focus = squeeze_whitespace(analyst_focus)
    if analyst_role or analyst_focus:
        prompt.append("Tailor the analysis to the analyst profile below while staying grounded in the supplied report context.")
        if analyst_role:
            prompt.append(f"Analyst role: {analyst_role}")
        if analyst_focus:
            prompt.append(f"Analyst focus: {analyst_focus}")
        prompt.append("Concentrate on the implications, decisions, risks, opportunities, and uncertainties most relevant to this analyst.")

    if question == PRESET_ASSUMPTIONS:
        prompt.append("Focus on the report's assumptions, dependencies, and unstated premises. Separate assumptions grounded in the report from your inferences about its framing.")
    elif question == PRESET_CERTAINTY:
        prompt.append("Use two headings: 'What the report supports' and 'What remains uncertain'.")
    elif question == PRESET_SYSTEMS:
        prompt.append("Explain the broader context, institutions, incentives, and systems described or implied by the report. Stay grounded in the provided context.")
    elif question == PRESET_MISLEADING:
        prompt.append("Identify plausible reasons this section could be wrong, incomplete, slanted, outdated, or misleading. Distinguish between issues the report itself signals and your inference about reporting risks.")
        prompt.append("Use two headings: 'Possible sources of error or distortion' and 'Why these risks matter here'.")
    elif question == PRESET_NEAR_FUTURE:
        prompt.append("Infer the near future only from the supplied context. Keep the horizon short and explicit. Separate direct indications from cautious inferences.")
        prompt.append("Use two headings: 'Near-term developments suggested by the report' and 'Limits on confidence'.")
    else:
        prompt.append("Answer the user's question directly. If the report is insufficient, say what evidence would be needed.")

    prompt.extend(
        [
            "",
            f"Report title: {report_title or 'Unknown'}",
            f"Cluster: {cluster_title or 'Unknown'}",
            f"Section: {page_title or 'Unknown'}",
            f"Question: {question}",
            "",
            "Report context:",
            context,
            "",
            "Write a grounded answer that helps the reader think more deeply about the report without overstating what the report proves.",
        ]
    )
    return "\n".join(prompt)


class AnalysisEngine:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if args.use_gpu else "cpu"
        self._lock = threading.Lock()
        self._initialized = False
        self._provider = None
        self._model_name = ""
        self._model_description = ""
        self._client = None
        self._tokenizer = None
        self._model = None

    @property
    def model_description(self):
        return self._model_description

    def _initialize(self):
        if self._initialized:
            return

        if has_openai_compat(self.args):
            self._provider = "openai"
            self._model_name = self.args.generation_model or "gpt-4"
            self._model_description = describe_openai_endpoint(self._model_name, self.args.openai_base_url)
            self._client = build_openai_client(self.args.openai_api_key, self.args.openai_base_url)
        elif self.args.niprgpt_api_key:
            self._provider = "niprgpt"
            self._model_name = self.args.generation_model or "Gemini 1.5 Pro"
            self._model_description = f"NIPRGPT {self._model_name}"
        elif self.args.asksage_api_key:
            if AskSageClient is None:
                raise RuntimeError("asksageclient is required when using AskSage for deeper analysis")
            self._provider = "asksage"
            self._model_name = self.args.generation_model or "google-gemini-2.5-pro"
            self._model_description = f"AskSage {self._model_name}"
            self._client = AskSageClient(
                self.args.asksage_email,
                self.args.asksage_api_key,
                user_base_url="https://api.genai.army.mil/user",
                server_base_url="https://api.genai.army.mil/server",
            )
        elif self.args.huggingface_api_key:
            os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
            os.environ.setdefault("USE_TF", "0")
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._provider = "huggingface"
            self._model_name = self.args.generation_model or "meta-llama/Llama-3.2-1B-Instruct"
            self._model_description = f"HuggingFace {self._model_name}"
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, token=self.args.huggingface_api_key)
            self._model = AutoModelForCausalLM.from_pretrained(self._model_name, token=self.args.huggingface_api_key)
            self._model.to(self.device)
        else:
            raise RuntimeError(
                "No deeper-analysis provider configured. Set an OpenAI-compatible endpoint, HuggingFace API key, NIPRGPT API key, or AskSage API key."
            )

        self._initialized = True

    def answer(self, question, report_title, cluster_title, page_title, context, analyst_role="", analyst_focus=""):
        with self._lock:
            self._initialize()
            trimmed_context, truncated = limit_context(context, self.args.max_context_chars)
            prompt = build_analysis_prompt(
                question,
                report_title,
                cluster_title,
                page_title,
                trimmed_context,
                analyst_role or getattr(self.args, "analyst_role", ""),
                analyst_focus or getattr(self.args, "analyst_focus", ""),
            )

            if self._provider == "openai":
                answer = self._answer_openai(prompt)
            elif self._provider == "niprgpt":
                answer = self._answer_niprgpt(prompt)
            elif self._provider == "asksage":
                answer = self._answer_asksage(prompt)
            else:
                answer = self._answer_huggingface(prompt)

        if truncated:
            answer = answer.rstrip() + "\n\nNote: the report context was truncated for length before analysis."

        return {
            "answer": answer.strip(),
            "model": self._model_description,
        }

    def _answer_openai(self, prompt):
        result = self._client.chat.completions.create(
            model=self._model_name,
            messages=[
                {
                    "role": "system",
                    "content": "You analyze SmartBook report sections and answer only from the supplied context.",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=self.args.max_tokens,
            top_p=1,
            frequency_penalty=0,
            presence_penalty=0,
        )
        return (result.choices[0].message.content or "").strip()

    def _answer_niprgpt(self, prompt):
        response = requests.post(
            "https://api.niprgpt.mil/v1/chat/completions",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.args.niprgpt_api_key}",
            },
            json={
                "model": self._model_name,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        return (payload["choices"][0]["message"]["content"] or "").strip()

    def _answer_asksage(self, prompt):
        result = self._client.query(model=self._model_name, message=prompt)
        return (result.get("message") or "").strip()

    def _answer_huggingface(self, prompt):
        if "cuda" in self.device:
            input_ids = self._tokenizer(prompt, return_tensors="pt", truncation=True).input_ids.cuda()
        else:
            input_ids = self._tokenizer(prompt, return_tensors="pt", truncation=True).input_ids

        outputs = self._model.generate(
            input_ids=input_ids,
            max_new_tokens=self.args.max_tokens,
            do_sample=True,
            top_p=0.95,
            temperature=0.3,
        )
        decoded = self._tokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)[0]
        return decoded[len(prompt):].strip()


class SmartBookRequestHandler(SimpleHTTPRequestHandler):
    server_version = "SmartBookServer/1.0"

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path != "/api/deeper-analysis":
            self.send_error(404, "Not found")
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        try:
            raw_body = self.rfile.read(content_length)
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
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
            result = self.server.analysis_engine.answer(question, report_title, cluster_title, page_title, context)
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


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.web_dir = os.path.abspath(args.web_dir)

    if not os.path.isdir(args.web_dir):
        raise FileNotFoundError(f"Web directory not found: {args.web_dir}")

    handler = partial(SmartBookRequestHandler, directory=args.web_dir)

    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    httpd.analysis_engine = AnalysisEngine(args)

    print(f"Serving SmartBook from {args.web_dir}")
    print(f"Open http://{args.host}:{args.port}/")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
