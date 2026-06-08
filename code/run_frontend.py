import logging
import os
import json
import argparse
import hashlib
import re
from markdown_pdf import MarkdownPdf, Section
from pdf2docx import parse
import datetime
from docx import Document


WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
}


def squeeze_whitespace(text):
    return " ".join((text or "").split())


def write_summary(cluster_method, question_method, timestamp, pdf, analyst_role="", analyst_focus=""):
    text = f"This SmartBook was generated on {timestamp}. It uses the {cluster_method} clustering method and {question_method} question generation method."
    analyst_role = squeeze_whitespace(analyst_role)
    analyst_focus = squeeze_whitespace(analyst_focus)
    if analyst_role:
        text += f"\n\nIt was tailored for an analyst in the role: {analyst_role}."
    if analyst_focus:
        text += f"\n\nPriority focus areas: {analyst_focus}"
    pdf.add_section(Section(text))

def write_toc(toc, date, pdf, doc):
    text = f"{date}\n\n"
    doc.add_heading(date, level=1)

    for headline, questions in toc.items():
        text = text + f"\n{headline}\n"
        for question in questions:
            text = text + f"- {question}\n"
    
    pdf.add_section(Section(text))


def build_safe_page_name(question):
    normalized = question.replace(" ?", "?").strip()
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", normalized).strip(" .-_")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug:
        slug = "question"
    if slug.upper() in WINDOWS_RESERVED_NAMES:
        slug = f"question-{slug.lower()}"

    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:8]
    slug = slug[:48].rstrip(" .-_") or "question"
    return f"{slug}-{digest}"

def format_md(pages_dir, question, summary, claims, pdf):
    question = question.replace(" ?", "?")
    
    # TODO: edit with reference colors
    summary = summary 

    write_summary = f"# {question}\n\n## Summary\n{summary}\n\n## Claims\n| Claim Sentence | Context |\n|---|---|\n"

    count = 1
    citations = "\n"
    for claim in claims:
        if 'sentence' not in claim.keys(): continue
        sentence = claim['sentence']
        context = claim['context']
        url = claim['url'].replace("\n","").replace("\\n","")
        write_summary = write_summary + f"|<font color=\"#FF3399\">[{count}]</font> {sentence} <a href=\"{url}\" target=\"_blank\">Source</a>|{context}|\n"
        citations = citations + f"[{count}] {url}\n\n"
        count += 1

    write_summary = write_summary + citations

    page_name = build_safe_page_name(question)
    filepath = os.path.join(pages_dir, page_name + ".md")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(write_summary)
    pdf.add_section(Section(write_summary, toc=True))

    return page_name, page_name + ".md"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Parser')
    parser.add_argument("--smartbook_output_dir", type=str, help="path to the SmartBook output directory")
    parser.add_argument("--tmp_output_dir", type=str, help="path to the SmartBook output directory")
    parser.add_argument("--date_groupings", type=str, help="Date label for demo")
    parser.add_argument("--cluster_method", type=str, help="cluster style")
    parser.add_argument("--question_method", type=str, help="question style")
    parser.add_argument("--analyst_role", type=str, default="", help="Analyst role for this SmartBook")
    parser.add_argument("--analyst_focus", type=str, default="", help="Analyst focus areas for this SmartBook")
    
    args = parser.parse_args()

    # Provide a human readable mapping for the date ranges
    if args.date_groupings:
            date_groupings = {".": args.date_groupings}

    logger = logging.getLogger()
    logging.basicConfig(format='%(asctime)s: %(levelname)s: %(message)s')
    logging.root.setLevel(level=logging.INFO)
    logger.info("Received request.")

    if not os.path.exists(os.path.join(args.tmp_output_dir, "pages")):
        os.mkdir(os.path.join(args.tmp_output_dir, "pages"))

    pdf = MarkdownPdf(toc_level=2, optimize=True)
    pdf.meta["title"] = "ARL SmartBook Lite"

    doc = Document()

    data = {"data": []}
    for datepath, longform in date_groupings.items():
        logger.info(f"Processing {datepath} {longform}")

        timestamp = f"{datetime.datetime.now():%Y-%m-%d_%H-%M-%S}"
        write_summary(args.cluster_method, args.question_method, timestamp, pdf, args.analyst_role, args.analyst_focus)

        table_of_contents = {}
        summaries = json.load(open(os.path.join(args.tmp_output_dir, datepath, f"output_summaries_{args.cluster_method}_{args.question_method}.json"), "r", encoding="utf-8"))
        for id, id_items in summaries.items():
            cluster_headline = id_items['cluster_headline']
            table_of_contents[cluster_headline] = []
            questions = id_items['questions']
            for question, claims in questions.items():
                table_of_contents[cluster_headline].append(question)
        write_toc(table_of_contents, longform, pdf, doc)

        ############        

        pdf.add_section(Section(f"# Date: {longform}", toc=True))
        
        date_dict = {"title": longform, "sections": []}
        
        for id, id_items in summaries.items():
            cluster_headline = id_items['cluster_headline']

            pdf.add_section(Section(f"# Cluster: {cluster_headline}", toc=True))
            doc.add_heading(cluster_headline, level=2)

            questions = id_items['questions']
            
            question_section = []
            for question, claims in questions.items():

                # Write word doc
                doc.add_heading(question, level=3)
                doc.add_paragraph("Summary")
                doc.add_paragraph(claims['summary'])
                doc.add_paragraph("Claims")

                table = doc.add_table(rows=len(claims['claims'])+1, cols=2)
                headers = ['Claim Sentence', 'Context']
                for i, header in enumerate(headers):
                    table.cell(0, i).text = header

                # Fill the table with sample data
                data_question = []
                count = 1
                for claim in claims['claims']:
                    if 'sentence' not in claim.keys(): continue

                    sentence = f"[{count}] {claim['sentence']}."
                    table.cell(count, 0).text = sentence
                    table.cell(count, 1).text = claim['context']
                    
                    doc.add_paragraph(f"[{count}] {claim['url']}")
                    count += 1

                claim_id, filepath = format_md(os.path.join(args.tmp_output_dir, "pages"), question, claims['summary'], claims['claims'], pdf)
                question_section.append({"id": claim_id, "title": question, "url": filepath})
            
            sections = {"title": cluster_headline, "sections": question_section}
            date_dict["sections"].append(sections)

        data["data"].append(date_dict)

    json.dump(data, open(os.path.join(args.tmp_output_dir, "vbcfg.json"), "w", encoding="utf-8"), indent=4)

    pdf.save(os.path.join(args.smartbook_output_dir, f"smartbook_{timestamp}_{args.cluster_method}_{args.question_method}.pdf"))
    doc.save(os.path.join(args.smartbook_output_dir, f"smartbook_{timestamp}_{args.cluster_method}_{args.question_method}.docx"))
