#from openai.error import RateLimitError
#import backoff
import json
import os
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
from tqdm import tqdm
from transformers import T5Tokenizer, T5ForConditionalGeneration, AutoTokenizer, AutoModelForCausalLM
from copy import deepcopy
from sentence_transformers import CrossEncoder
import random
import numpy as np
import argparse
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

    guidance = ["Tailor the questions to the analyst profile below."]
    if analyst_role:
        guidance.append("Analyst role: " + analyst_role)
    if analyst_focus:
        guidance.append("Analyst focus: " + analyst_focus)
    guidance.append(
        "Prioritize questions that are most useful for this analyst's mission and stated focus areas. "
        "Concentrate on implications, decisions, risks, opportunities, and uncertainties relevant to that focus while staying grounded in the chapter name and provided context."
    )
    return "\n".join(guidance)


def get_questions_from_openai(client, prompt, model_name):
    chatgpt_output = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": ""},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        max_tokens=256,
        top_p=1,
        frequency_penalty=0,
        presence_penalty=0,
    )
    questions = (chatgpt_output.choices[0].message.content or "").strip()
    return questions


def get_questions_from_asksage(client, prompt, model_name):
    asksage_output = client.query(
                model=model_name,
                message=prompt
            )
    questions = asksage_output["message"]
    return questions


def get_questions_from_niprgpt(prompt, model_name):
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


def get_questions_from_hf(model, tokenizer, prompt):
    if "cuda" in device:
        input_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids.cuda()
    else:
        input_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids
    outputs = model.generate(input_ids=input_ids, max_new_tokens=256, do_sample=True, top_p=1,temperature=0.7) #pad_token_id=tokenizer.eos_token_id)
    questions = tokenizer.batch_decode(outputs.detach().cpu().numpy(), skip_special_tokens=True)[0][len(prompt):]
    return questions


def get_model():
    model_name = ""
    tokenizer = None
    model = None
    client = None

    if has_openai_compat(args):
        # Set a default model for OpenAI if provided a key but no model
        if args.generation_model_path == "":
            model_name = "gpt-4"
        else:
            model_name = args.generation_model_path
        print(f"Using: {describe_openai_endpoint(model_name, args.openai_base_url)}")
        client = build_openai_client(args.openai_api_key, args.openai_base_url)
    
    elif args.niprgpt_api_key != "":
        # Set a default model for NIPRGPT if provided a key but no model
        if args.generation_model_path == "":
            model_name = "Gemini 1.5 Pro"
        else:
            model_name = args.generation_model_path
        print(f"Using: NIPRGPT model {model_name}")

    elif args.asksage_api_key != "":
        # Set a default model for AskSage if provided a key but no model
        if args.generation_model_path == "":
            model_name = "google-gemini-2.5-pro"
        else:
            model_name = args.generation_model_path
        if AskSageClient is None:
            raise ImportError("asksageclient is required when using --asksage_api_key")
        client = AskSageClient(args.asksage_email, args.asksage_api_key, user_base_url='https://api.genai.army.mil/user',server_base_url='https://api.genai.army.mil/server')
        print(f"Using AskSage model {model_name}")

    elif args.huggingface_api_key != "":
        # Set a default model for HuggingFace if provided a key but no model
        if args.generation_model_path == "":
            model_name = "meta-llama/Llama-3.2-1B-Instruct"
        else:
            model_name = args.generation_model_path
        print(f"Using: HuggingFace model {model_name}")

        tokenizer = AutoTokenizer.from_pretrained(model_name, token=args.huggingface_api_key)
        model = AutoModelForCausalLM.from_pretrained(model_name, token=args.huggingface_api_key)
        model.to(device)

    return model_name, tokenizer, model, client


def generate_questions_emergent(data, args, device):
    model_name, tokenizer, model, client = get_model()
    analyst_guidance = build_analyst_guidance(args)

    for cluster_index in tqdm(data):
        item = data[cluster_index]
        articles = item["cluster_articles"]
        headline = item["cluster_headline"]
        input = "You are a helpful assistant that will brainstorm strategic questions given chapter names and provided context. Ensure that the strategic question can be answered from the chapter name and context.\nChapter Name: " + headline + " during the Russia-Ukraine crisis\n\nContext:\n"
        if analyst_guidance:
            input = input.replace("\nChapter Name:", "\n" + analyst_guidance + "\n\nChapter Name:", 1)

        index = 1
        for article in articles:
            if article["original_text"].strip() != "": 
                input += "[" + str(index+1) + "] " + article["original_text"].strip() + "\n"
                index += 1
        
        #input += "\n\nWhat are some strategic questions for the chapter about " + headline + "?"
        #input += "\nStrategic questions:"
        input += "\nStrategic questions:\n1. "

        data[cluster_index]["questions"] = list()

        for _ in range(0,3):
            if has_openai_compat(args):
                questions = get_questions_from_openai(client, input, model_name)
            elif args.niprgpt_api_key != "":
                questions = get_questions_from_niprgpt(input, model_name)
            elif args.asksage_api_key != "":
                questions = get_questions_from_asksage(client, input, model_name)
            elif args.huggingface_api_key != "":
                questions = get_questions_from_hf(model, tokenizer, input)

            data[cluster_index]["questions"].append(questions)
        
        data[cluster_index]["article_titles"] = list()
        for article in item["cluster_articles"]:
            data[cluster_index]["article_titles"].append(article["title"].split("\n")[0].strip()) # modified to use the new title variable
        data[cluster_index]["question_sets"] = list()
        for question in item["questions"]:
            data[cluster_index]["question_sets"].append(question.split("\n"))
        data[cluster_index]["cluster_articles"]
        del data[cluster_index]["questions"]

    return data

def generate_questions_reference(data, args, device):
    model_name, tokenizer, model, client = get_model()
    analyst_guidance = build_analyst_guidance(args)

    for cluster_index in tqdm(data):
        item = data[cluster_index]
        articles = item["cluster_articles"]
        headline = item["cluster_headline"]

        if "ref" in cluster_index:
            reference = item["reference_text"]
            input = f"You are a helpful assistant that will brainstorm strategic questions given chapter names, a reference phrase, and provided context. Ensure that the strategic" \
                    f"question can be answered from the chapter name, reference, and context.\nChapter Name: {headline} during the Russia-Ukraine crisis\n\n" \
                    f"Reference: {reference}\n\nContext:\n"
        else:
            input = f"You are a helpful assistant that will brainstorm strategic questions given chapter names and provided context. Ensure that the strategic" \
                f"question can be answered from the chapter name and context.\nChapter Name: {headline} during the Russia-Ukraine crisis\n\nContext:\n"
        if analyst_guidance:
            input = input.replace("\nChapter Name:", "\n" + analyst_guidance + "\n\nChapter Name:", 1)

        index = 1
        for article in articles:
            if article["original_text"].strip() != "": 
                input += "[" + str(index+1) + "] " + article["original_text"].strip() + "\n"
                index += 1
        
        input += "\nStrategic questions:\n1. "

        data[cluster_index]["questions"] = list()

        for _ in range(0,3):
            if has_openai_compat(args):
                questions = get_questions_from_openai(client, input, model_name)
            elif args.niprgpt_api_key != "":
                questions = get_questions_from_niprgpt(input, model_name)
            elif args.asksage_api_key != "":
                questions = get_questions_from_asksage(client, input, model_name)
            elif args.huggingface_api_key != "":
                questions = get_questions_from_hf(model, tokenizer, input)

            data[cluster_index]["questions"].append(questions)
        
        data[cluster_index]["article_titles"] = list()
        for article in item["cluster_articles"]:
            data[cluster_index]["article_titles"].append(article["title"].split("\n")[0].strip()) # modified to use the new title variable
        data[cluster_index]["question_sets"] = list()
        for question in item["questions"]:
            data[cluster_index]["question_sets"].append(question.split("\n"))
        data[cluster_index]["cluster_articles"]
        del data[cluster_index]["questions"]

    return data



# Do this once per cluster. Will only expect questions about this topic
def generate_questions_input_phrases(data, args, device):
    model_name, tokenizer, model, client = get_model()

    input_phrases = args.input_phrases
    analyst_guidance = build_analyst_guidance(args)

    for cluster_index in tqdm(data):
        item = data[cluster_index]
        articles = item["cluster_articles"]
        headline = item["cluster_headline"]

        data[cluster_index]["questions"] = list()

        # Iterate through comma delineated phrases
        input_phrases = input_phrases.replace(",",",\n")
        phrase_list = input_phrases.split("\n")
        for phrase in phrase_list:
            phrase = phrase.rstrip().lstrip().replace(",","")
            print(phrase)
        
            input = f"You are a helpful assistant that will brainstorm strategic questions given chapter names, a reference phrase, and provided context. Ensure that the strategic" \
                        f"question can be answered from the chapter name, reference phrase, and context.\nChapter Name: {headline} during the Russia-Ukraine crisis\n\n" \
                        f"Reference: {phrase}\n\nContext:\n"
            if analyst_guidance:
                input = input.replace("\nChapter Name:", "\n" + analyst_guidance + "\n\nChapter Name:", 1)

            index = 1
            for article in articles:
                if article["original_text"].strip() != "": 
                    input += "[" + str(index+1) + "] " + article["original_text"].strip() + "\n"
                    index += 1
            
            input += "\nStrategic questions:\n1. "

            for _ in range(0,3):
                if has_openai_compat(args):
                    questions = get_questions_from_openai(client, input, model_name)
                elif args.niprgpt_api_key != "":
                    questions = get_questions_from_niprgpt(input, model_name)
                elif args.asksage_api_key != "":
                    questions = get_questions_from_asksage(client, input, model_name)
                elif args.huggingface_api_key != "":
                    questions = get_questions_from_hf(model, tokenizer, input)

                data[cluster_index]["questions"].append(questions)
            
        data[cluster_index]["article_titles"] = list()
        for article in item["cluster_articles"]:
            data[cluster_index]["article_titles"].append(article["title"].split("\n")[0].strip()) # modified to use the new title variable
        data[cluster_index]["question_sets"] = list()
        for question in item["questions"]:
            data[cluster_index]["question_sets"].append(question.split("\n"))
        data[cluster_index]["cluster_articles"]
        del data[cluster_index]["questions"]

    return data


# Do this once per cluster. Will only expect the same question per cluster
def generate_questions_input_questions(data, args, device):
    input_questions = args.input_questions

    for cluster_index in tqdm(data):
        item = data[cluster_index]
        articles = item["cluster_articles"]
        headline = item["cluster_headline"]
        
        input_questions = input_questions.replace("?","?\n")
        question_list = input_questions.split("\n")

        data[cluster_index]["picked_questions"] = list()
        data[cluster_index]["article_titles"] = list()
        for article in item["cluster_articles"]:
            data[cluster_index]["article_titles"].append(article["title"].split("\n")[0].strip()) 

        for question in question_list:
            question = question.rstrip().lstrip()
            if len(question) <= 0: continue
            data[cluster_index]["picked_questions"].append(question)
        data[cluster_index]["cluster_articles"]

    return data

def expand_questions(data, expand_question_model_path, device):
    tokenizer = T5Tokenizer.from_pretrained(expand_question_model_path)
    model = T5ForConditionalGeneration.from_pretrained(expand_question_model_path)
    model.to(device)
    for cluster_index in tqdm(data):
        cluster = data[cluster_index]
        title = cluster["cluster_headline"]
        data[cluster_index]["expanded_questions"] = list()
        for question_set in cluster["question_sets"]:
            expand_questions = list()
            question_base = " ".join(question_set[0].split()[1:])
            expand_questions.append(question_base)

            for question in question_set[1:]:
                context = title + " ||| " + question_base + " ||| " + " ".join(question.split()[1:])
                
                if args.use_gpu:
                    input_ids = tokenizer(context,return_tensors="pt").input_ids.cuda()
                else:
                    input_ids = tokenizer(context,return_tensors="pt").input_ids
                
                outputs = model.generate(input_ids, max_length=100)
                question_new = tokenizer.decode(outputs[0], skip_special_tokens=True)
                expand_questions.append(question_new)
            data[cluster_index]["expanded_questions"].append(deepcopy(expand_questions))

    return data

def filter_questions(data):
    for cluster_index in tqdm(data):
        data[cluster_index]["filtered_questions"] = list()
        cluster = data[cluster_index]
        for question_set in cluster["expanded_questions"]:
            filtered_questions = list()
            for question in question_set:
                question = question.strip()
                if question and question[-1] == "?":
                    if " I " in question or " me " in question or " you " in question or "I'll" in question:
                        continue # Skip artifacts from LLM generation
                    else:
                        filtered_questions.append(question)
                    
            if len(filtered_questions) >= 1:
                data[cluster_index]["filtered_questions"].append(deepcopy(filtered_questions))
    return data

def remove_duplicates(data, duplicate_question_model_path, threshold, device):
    model = CrossEncoder(duplicate_question_model_path, device=device)
    for cluster_index in tqdm(data):
        cluster = data[cluster_index]
        print("Title: ", cluster["cluster_headline"])
        print("\n")
        all_questions = list()
        for s in cluster["filtered_questions"]:
            all_questions.extend(s)
        if len(all_questions) == 0:
            return data

        # Post-processing question format
        if all_questions[0].startswith("is "): all_questions[0] = all_questions[0].replace("is ", "What is ", 1)
        if all_questions[0].startswith("are "): all_questions[0] = all_questions[0].replace("are ", "What are ", 1)
        if all_questions[0].startswith("might "): all_questions[0] = all_questions[0].replace("might ", "What might ", 1)
        if all_questions[0].startswith("opportunities "): all_questions[0] = all_questions[0].replace("opportunities ", "What opportunities ", 1)
        if all_questions[0].startswith("consequences "): all_questions[0] = all_questions[0].replace("consequences ", "What consequences ", 1)
        all_questions[0] = all_questions[0].replace(" ?", "?").replace(" ,", ",")
        all_questions[0] = all_questions[0][:1].capitalize() + all_questions[0][1:]

        qset = [all_questions[0]]
        for question in all_questions[1:]:
            q_list = [(q, question) for q in qset]
            scores = model.predict(q_list)
            max_si = np.argmax(scores)
            if np.max(scores) < threshold:
                # Post-processing questions format
                if " I " in question or " me " in question or " you " in question or "I'll" in question or "chapter names" in question: continue
                if question.startswith("is "): question = question.replace("is ", "What is ", 1)
                if question.startswith("are "): question = question.replace("are ", "What are ", 1)
                if question.startswith("might "): question = question.replace("might ", "What might ", 1)
                if question.startswith("opportunities "): question = question.replace("opportunities ", "What opportunities ", 1)
                if question.startswith("consequences "): question = question.replace("consequences ", "What consequences ", 1)
                question = question.replace(" ?", "?").replace(" ,", ",")
                question = question[:1].capitalize() + question[1:]
                qset.append(question)
                
        data[cluster_index]["unique_questions"] = deepcopy(qset)
        qset = qset[1:]
        random.shuffle(qset)
        data[cluster_index]["picked_questions"] = list()
        data[cluster_index]["picked_questions"].append(data[cluster_index]["unique_questions"][0])
        data[cluster_index]["picked_questions"].extend(qset[:4])
    
    return data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Parser')
    parser.add_argument("--use_gpu", action='store_true', help="whether to use the GPU")
    parser.add_argument("--openai_api_key", type=str, default="", help="OpenAI or OpenAI-compatible API key")
    parser.add_argument("--openai_base_url", type=str, default="", help="Base URL for an OpenAI-compatible API")
    parser.add_argument("--cluster_method", type=str, help="cluster method")
    parser.add_argument("--question_method", type=str, help="question method")
    parser.add_argument("--input_phrases", type=str, default="", help="input phrase")
    parser.add_argument("--input_questions", type=str, default="", help="input question")
    parser.add_argument("--huggingface_api_key", type=str, default="", help="Huggingface API Key")
    parser.add_argument("--niprgpt_api_key", type=str, default="", help="NIPRGPT API Key")
    parser.add_argument("--asksage_api_key", type=str, default="", help="AskSage API Key")
    parser.add_argument("--asksage_email", type=str, default="", help="AskSage Email Address")
    parser.add_argument("--duplicate_threshold", type=float, default=0.8, help="Threshold to use for removing duplicate questions")
    parser.add_argument("--generation_model_path", type=str, default="", help="Path to question generation model")
    parser.add_argument("--expand_question_model_path", type=str, help="Path to question expansion model")
    parser.add_argument("--duplicate_question_model_path", type=str, help="Path to duplicate question detection model")
    parser.add_argument("--output_dir", type=str, help="path to output directory")
    parser.add_argument("--input_dir", type=str, help="path to input directory")
    parser.add_argument("--analyst_role", type=str, default="", help="Analyst role to guide generation")
    parser.add_argument("--analyst_focus", type=str, default="", help="Analyst focus areas to guide generation")

    args = parser.parse_args()
    if "input_questions" not in args.question_method:
        assert has_openai_compat(args) or args.huggingface_api_key != "" or args.niprgpt_api_key != "" or args.asksage_api_key != ""

    if args.use_gpu:
        device = "cuda"
    else:
        device = "cpu"
    print("Question generation on device: ", device)

    headline_data = json.load(open(os.path.join(args.input_dir, f"output_headline_{args.cluster_method}.json")))

    if "emergent" in args.question_method:
        questions = generate_questions_emergent(headline_data, args, device)

    elif "reference" in args.question_method:
        questions = generate_questions_reference(headline_data, args, device)

    elif "input_phrases" in args.question_method:
        # If the variable isn't defined, give a warning
        if len(args.input_phrases) > 0:
            questions = generate_questions_input_phrases(headline_data, args, device)
        else: 
            print("INPUT_PHRASES not defined. Will not run question generation. Please define in docker compose")

    elif "input_questions" in args.question_method:
        if len(args.input_questions) > 0:
            questions = generate_questions_input_questions(headline_data, args, device)
        else:
            print("INPUT_QUESTIONS not defined. Will not run question generation. Please define in docker compose")
    
    else: 
        print("QUESTION_METHOD is not properly defined. Please check the variable in the docker compose file.")

    json.dump(questions, open(os.path.join(args.output_dir, f"output_questions_intermediate_{args.cluster_method}_{args.question_method}.json"), "w"), indent=4)

    if "input_questions" not in args.question_method:
        expanded_questions = expand_questions(questions, args.expand_question_model_path, device)
        filtered_questions = filter_questions(expanded_questions)
        final_questions = remove_duplicates(filtered_questions, args.duplicate_question_model_path, args.duplicate_threshold, device)
    else:
        final_questions = questions
    
    json.dump(final_questions, open(os.path.join(args.output_dir, f"output_questions_{args.cluster_method}_{args.question_method}.json"), "w"), indent=4)
