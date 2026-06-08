from tqdm import tqdm
from copy import deepcopy
import argparse
import json
import os
import re
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
from transformers import AutoTokenizer, AutoModelForCausalLM
#from openai.error import RateLimitError
import backoff
import requests
from openai_compat import build_openai_client, describe_openai_endpoint, has_openai_compat

try:
    from asksageclient import AskSageClient
except ImportError:
    AskSageClient = None


def squeeze_whitespace(text):
    return " ".join((text or "").split())


def build_analyst_guidance(args):
    analyst_role = squeeze_whitespace(getattr(args, "analyst_role", ""))
    analyst_focus = squeeze_whitespace(getattr(args, "analyst_focus", ""))
    if not analyst_role and not analyst_focus:
        return ""

    guidance = ["Tailor the summary to the analyst profile below."]
    if analyst_role:
        guidance.append("Analyst role: " + analyst_role)
    if analyst_focus:
        guidance.append("Analyst focus: " + analyst_focus)
    guidance.append(
        "Emphasize the facts, implications, risks, opportunities, actors, and uncertainties most relevant to this analyst while staying fully grounded in the provided answers and contexts."
    )
    return "\n".join(guidance)


def clean_summary_output(summary):
    summary = (summary or "").strip()
    if not summary:
        return ""

    # Some reasoning models emit visible <think> blocks before the answer.
    summary = re.sub(r"(?is)<think>.*?</think>", "", summary).strip()
    summary = re.sub(r"(?is)^<think>\s*", "", summary).strip()

    for line in summary.splitlines():
        paragraph = line.strip()
        if not paragraph:
            continue
        if paragraph.lower() in {"<think>", "</think>"}:
            continue
        if paragraph.endswith("["):
            paragraph = paragraph[:-1].rstrip()
        return paragraph

    return ""

def get_summary_from_openai(client, prompt, model_name):
    chatgpt_output = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": "Write only the final cited SmartBook summary paragraph. Do not include chain-of-thought or <think> tags."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=512,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
    )
    summary = (chatgpt_output.choices[0].message.content or "").strip()
    return summary


def get_summary_from_asksage(client, prompt, model_name):
    asksage_output = client.query(
                model=model_name,
                message=prompt
            )
    summary = asksage_output["message"]
    return summary


def get_summary_from_niprgpt(prompt, model_name):
    # API endpoint
    url = "https://api.niprgpt.mil/v1/chat/completions"

    # Request headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {args.niprgpt_api_key}"
    }

    # Request payload
    data = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    }
    niprgpt_output = requests.post(url, headers=headers, json=data)

    # Check and print the response
    if niprgpt_output.status_code == 200:
        questions = niprgpt_output.json()["choices"][0]["message"]["content"]
        return questions
    else:
        print(f"Request failed with status code {niprgpt_output.status_code}")
        print(niprgpt_output.text)
        return []


def get_summary_from_hf(model, tokenizer, prompt, device):
    if "cuda" in device:
        input_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids.cuda()
    else:
        input_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids
        
    outputs = model.generate(input_ids=input_ids, max_new_tokens=256, do_sample=True, top_p=1,temperature=0.7)
    summary = tokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)[0][len(prompt):]
    return summary


def run_summarization(data, args, device):
    model_name = ""
    tokenizer = None
    model = None
    client = None
    analyst_guidance = build_analyst_guidance(args)

    if has_openai_compat(args):
        # Set a default model for OpenAI if provided a key but no model
        if args.generation_model_path == "":
                model_name = "gpt-4"
        else:
            model_name = args.generation_model_path
        print(f"Using {describe_openai_endpoint(model_name, args.openai_base_url)}")
        client = build_openai_client(args.openai_api_key, args.openai_base_url)
        
    elif args.niprgpt_api_key != "":
        # Set a default model for NIPRGPT if provided a key but no model
        if args.generation_model_path == "Gemini 1.5 Pro":
            model_name = ""
        else:
            model_name = args.generation_model_path
        print(f"Using NIPRGPT model {model_name}")

    elif args.asksage_api_key != "":
        # Set a default model for AskSage if provided a key but no model
        if args.generation_model_path == "":
            model_name = "google-gemini-2.5-pro"
        else:
            model_name = args.generation_model_path
        print(f"Using AskSage model {model_name}")
        if AskSageClient is None:
            raise ImportError("asksageclient is required when using --asksage_api_key")
        client = AskSageClient(args.asksage_email, args.asksage_api_key, user_base_url='https://api.genai.army.mil/user',server_base_url='https://api.genai.army.mil/server')

    elif args.huggingface_api_key != "":
        # Set a default model for HuggingFace if provided a key but no model
        if args.generation_model_path == "":
            model_name = "meta-llama/Llama-3.2-1B-Instruct"
        else:
            model_name = args.generation_model_path
        print(f"Using HuggingFace model {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_name, token=args.huggingface_api_key)
        model = AutoModelForCausalLM.from_pretrained(model_name, token=args.huggingface_api_key)
        model.to(device)

    
    for cluster_index in tqdm(data):
        cluster = data[cluster_index]
        print("Event: ", cluster["cluster_headline"])
        data[cluster_index]["questions"] = dict()
        for question in tqdm(cluster["qa_output"]):
            # time.sleep(3)
            data[cluster_index]["questions"][question] = dict()
            data[cluster_index]["questions"][question]["claims"] = list()
            results = sorted(cluster["qa_output"][question].items(), key=lambda item: item[1]["rerank_score"], reverse=True)[:5]
            
            for answer in results:
                data[cluster_index]["questions"][question]["claims"].append(deepcopy(answer[1]))
            
            #inp_text = "You are given a set of contexts below:\n\n"
            inp_text = "You are a helpful assistant that will write coherent summaries given questions and provided answers and the full contexts the answers came from. Always cite for any factual claim. When citing several contexts, use [1][2][3]. Cite at least one context in each sentence. Do not include chain-of-thought, reasoning notes, or <think> tags."
            if analyst_guidance:
                inp_text += "\n" + analyst_guidance
            inp_text += "\nQuestion: " + question + "\n\nAnswers:"
            
            index = 1

            for answer in results:
                if "context" not in answer[1].keys(): continue
                inp_text += "\n[" + str(index) + "]" + answer[1]["context"]
                index += 1

            inp_text += "\n\nContext:"

            index = 1
            for answer in results:
                if "context" not in answer[1].keys(): continue
                inp_text += "\n[" + str(index) + "]" + answer[1]["sentence"]
                index += 1 

            inp_text = inp_text + "\n\nUsing the information above, write a coherent summary for " + question + "\n"
            inp_text = inp_text + "You should cite the appropriate contexts where necessary. Always cite for any factual claim. When citing several contexts, use [1][2][3]. Cite at least one context in each sentence. Write no more than one paragraph. Output only the final summary paragraph.\n\n"

            if has_openai_compat(args):
                summary = get_summary_from_openai(client, inp_text, model_name)
            elif args.niprgpt_api_key != "":
                summary = get_summary_from_niprgpt(inp_text, model_name)
            elif args.asksage_api_key != "":
                summary = get_summary_from_asksage(client, inp_text, model_name)
            elif args.huggingface_api_key != "":
                summary = get_summary_from_hf(model, tokenizer, inp_text, device)

            # Post-processing. The second paragraphs seem to be commentary from the LLM.
            summary_paragraph = clean_summary_output(summary)

            data[cluster_index]["questions"][question]["summary"] = summary_paragraph
        
        urls_mapping = {item["id"]:item["url"] for item in cluster["all_articles"]}
        for question in cluster["questions"]:
            for claim_index, claim_item in enumerate(cluster["questions"][question]["claims"]):
                data[cluster_index]["questions"][question]["claims"][claim_index]["url"] = "None"

                if "doc_id" in claim_item.keys(): 
                    if claim_item["doc_id"] in urls_mapping: 
                        data[cluster_index]["questions"][question]["claims"][claim_index]["url"] = urls_mapping[claim_item["doc_id"]]

        del data[cluster_index]["qa_output"]
        del data[cluster_index]["cnn_article_titles"]
        
        json.dump(data, open(os.path.join(args.output_dir, f"output_summaries_intermediate_{args.cluster_method}_{args.question_method}.json"), "w"), indent=4)     
    
    return data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Parser')
    parser.add_argument("--use_gpu", action='store_true', help="whether to use the GPU")
    parser.add_argument("--cluster_method", type=str, help="cluster style")
    parser.add_argument("--question_method", type=str, help="question style")
    parser.add_argument("--openai_api_key", type=str, default="", help="OpenAI or OpenAI-compatible API key")
    parser.add_argument("--openai_base_url", type=str, default="", help="Base URL for an OpenAI-compatible API")
    parser.add_argument("--huggingface_api_key", type=str, default="", help="Huggingface API Key")
    parser.add_argument("--niprgpt_api_key", type=str, default="", help="NIPRGPT API Key")
    parser.add_argument("--asksage_api_key", type=str, default="", help="AskSage API Key")
    parser.add_argument("--asksage_email", type=str, default="", help="AskSage Email Address")
    parser.add_argument("--output_dir", type=str, help="path to output directory")
    parser.add_argument("--input_dir", type=str, help="path to input directory")
    parser.add_argument("--generation_model_path", type=str, default="", help="Path to question generation model")
    parser.add_argument("--analyst_role", type=str, default="", help="Analyst role to guide summarization")
    parser.add_argument("--analyst_focus", type=str, default="", help="Analyst focus areas to guide summarization")

    args = parser.parse_args()
    assert has_openai_compat(args) or args.huggingface_api_key != "" or args.niprgpt_api_key != "" or args.asksage_api_key != ""

    if args.use_gpu:
        device = "cuda"
    else:
        device = "cpu"
    print("Summarization on device: ", device)

    claim_data = json.load(open(os.path.join(args.input_dir, f"output_claims_{args.cluster_method}_{args.question_method}.json")))
    summaries = run_summarization(claim_data, args, device)
    
    json.dump(summaries, open(os.path.join(args.output_dir, f"output_summaries_{args.cluster_method}_{args.question_method}.json"), "w"), indent=4)

    
