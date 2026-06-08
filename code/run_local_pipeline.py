import argparse
import os
import subprocess
import sys


def run_step(label, command, env):
    print(f"\n=== {label} ===")
    print(" ".join(command))
    subprocess.run(command, check=True, env=env)


def main():
    parser = argparse.ArgumentParser(description="Run the SmartBook pipeline locally without Docker")
    parser.add_argument("--input_dir", required=True, help="Directory containing input .txt articles")
    parser.add_argument("--output_dir", required=True, help="Directory for generated SmartBook outputs")
    parser.add_argument("--models_dir", default="models", help="Directory containing downloaded local pipeline models")
    parser.add_argument("--frontend_dir", default="frontend", help="Frontend repo root containing www/")
    parser.add_argument("--cluster_method", default="emergent", help="emergent or reference")
    parser.add_argument("--question_method", default="input_questions", help="emergent, reference, input_phrases, or input_questions")
    parser.add_argument("--input_phrases", default="", help="Comma-separated phrases for input_phrases mode")
    parser.add_argument("--input_questions", default="", help="Questions for input_questions mode")
    parser.add_argument("--generation_model", default="", help="Model name exposed by your LLM endpoint")
    parser.add_argument("--openai_api_key", default=os.environ.get("OPENAI_API_KEY", ""), help="API key for an OpenAI-compatible endpoint")
    parser.add_argument("--openai_base_url", default=os.environ.get("OPENAI_BASE_URL", ""), help="Base URL for an OpenAI-compatible endpoint")
    parser.add_argument("--huggingface_api_key", default="", help="HuggingFace API key")
    parser.add_argument("--niprgpt_api_key", default="", help="NIPRGPT API key")
    parser.add_argument("--asksage_api_key", default="", help="AskSage API key")
    parser.add_argument("--asksage_email", default="", help="AskSage email")
    parser.add_argument("--min_cluster", type=int, default=3, help="Minimum cluster size")
    parser.add_argument("--dates", default="", help="Date label written into the rendered SmartBook")
    parser.add_argument("--use_gpu", action="store_true", help="Use CUDA where supported")
    args = parser.parse_args()

    code_dir = os.path.dirname(os.path.abspath(__file__))
    root_dir = os.path.dirname(code_dir)
    output_tmp_dir = os.path.join(args.output_dir, "tmp")
    published_web_dir = os.path.join(args.output_dir, "web")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(output_tmp_dir, exist_ok=True)

    env = os.environ.copy()
    env["LOCAL_INPUT_DIR"] = os.path.dirname(os.path.abspath(args.input_dir))
    env.setdefault("TRANSFORMERS_NO_TF", "1")
    env.setdefault("USE_TF", "0")
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")

    python = sys.executable
    use_gpu_flag = ["--use_gpu"] if args.use_gpu else []

    clustering_cmd = [
        python,
        os.path.join(code_dir, "clustering_run.py"),
        "--cluster_method",
        args.cluster_method,
        "--input_dir",
        args.input_dir,
        "--output_dir",
        output_tmp_dir,
        "--min_cluster",
        str(args.min_cluster),
    ]

    headline_cmd = [
        python,
        os.path.join(code_dir, "headline_run.py"),
        "--cluster_method",
        args.cluster_method,
        "--output_dir",
        output_tmp_dir,
        "--headline_model_path",
        os.path.join(args.models_dir, "bart_headline_generator"),
    ] + use_gpu_flag

    question_cmd = [
        python,
        os.path.join(code_dir, "question_generation_run.py"),
        "--cluster_method",
        args.cluster_method,
        "--question_method",
        args.question_method,
        "--input_phrases",
        args.input_phrases,
        "--input_questions",
        args.input_questions,
        "--expand_question_model_path",
        os.path.join(args.models_dir, "t5-base-canard"),
        "--duplicate_question_model_path",
        os.path.join(args.models_dir, "quora-roberta-base"),
        "--input_dir",
        output_tmp_dir,
        "--output_dir",
        output_tmp_dir,
        "--generation_model_path",
        args.generation_model,
        "--openai_api_key",
        args.openai_api_key,
        "--openai_base_url",
        args.openai_base_url,
        "--huggingface_api_key",
        args.huggingface_api_key,
        "--niprgpt_api_key",
        args.niprgpt_api_key,
        "--asksage_api_key",
        args.asksage_api_key,
        "--asksage_email",
        args.asksage_email,
    ] + use_gpu_flag

    claim_cmd = [
        python,
        os.path.join(code_dir, "claim_extraction_run.py"),
        "--cluster_method",
        args.cluster_method,
        "--question_method",
        args.question_method,
        "--input_dir",
        output_tmp_dir,
        "--output_dir",
        output_tmp_dir,
        "--claim_model_path",
        os.path.join(args.models_dir, "qa_nq"),
        "--verification_model_path",
        os.path.join(args.models_dir, "tanda_roberta_large_asnq_wikiqa"),
    ] + use_gpu_flag

    summary_cmd = [
        python,
        os.path.join(code_dir, "summarization_run.py"),
        "--cluster_method",
        args.cluster_method,
        "--question_method",
        args.question_method,
        "--input_dir",
        output_tmp_dir,
        "--output_dir",
        output_tmp_dir,
        "--generation_model_path",
        args.generation_model,
        "--openai_api_key",
        args.openai_api_key,
        "--openai_base_url",
        args.openai_base_url,
        "--huggingface_api_key",
        args.huggingface_api_key,
        "--niprgpt_api_key",
        args.niprgpt_api_key,
        "--asksage_api_key",
        args.asksage_api_key,
        "--asksage_email",
        args.asksage_email,
    ] + use_gpu_flag

    frontend_cmd = [
        python,
        os.path.join(code_dir, "run_frontend.py"),
        "--cluster_method",
        args.cluster_method,
        "--question_method",
        args.question_method,
        "--smartbook_output_dir",
        args.output_dir,
        "--tmp_output_dir",
        output_tmp_dir,
        "--date_groupings",
        args.dates or os.path.basename(os.path.abspath(args.input_dir)),
    ]

    publish_cmd = [
        python,
        os.path.join(code_dir, "publish_local_frontend.py"),
        "--frontend_dir",
        args.frontend_dir,
        "--tmp_output_dir",
        output_tmp_dir,
        "--output_dir",
        published_web_dir,
    ]

    run_step("Clustering", clustering_cmd, env)
    run_step("Headline Generation", headline_cmd, env)
    run_step("Question Generation", question_cmd, env)
    run_step("Claim Extraction", claim_cmd, env)
    run_step("Summarization", summary_cmd, env)
    run_step("Frontend Rendering", frontend_cmd, env)
    run_step("Frontend Publish", publish_cmd, env)

    serve_cmd = [
        python,
        os.path.join(code_dir, "serve_smartbook.py"),
        "--web_dir",
        published_web_dir,
        "--host",
        "127.0.0.1",
        "--port",
        "8767",
    ]

    if args.generation_model:
        serve_cmd.extend(["--generation_model", args.generation_model])
    if args.openai_api_key:
        serve_cmd.extend(["--openai_api_key", args.openai_api_key])
    if args.openai_base_url:
        serve_cmd.extend(["--openai_base_url", args.openai_base_url])
    if args.huggingface_api_key:
        serve_cmd.extend(["--huggingface_api_key", args.huggingface_api_key])
    if args.niprgpt_api_key:
        serve_cmd.extend(["--niprgpt_api_key", args.niprgpt_api_key])
    if args.asksage_api_key:
        serve_cmd.extend(["--asksage_api_key", args.asksage_api_key])
    if args.asksage_email:
        serve_cmd.extend(["--asksage_email", args.asksage_email])

    serve_cmd += use_gpu_flag

    print(f"\nSmartBook files written to {args.output_dir}")
    print(f"Static viewer published to {published_web_dir}")
    print("Serve it with:")
    print(" ".join(f"\"{part}\"" if " " in part else part for part in serve_cmd))


if __name__ == "__main__":
    main()
