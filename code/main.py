import datetime
import logging
import os
import subprocess
import traceback


def days_hours_minutes(td):
    return f"{td.seconds//3600} hours {(td.seconds//60)%60} minutes {td.seconds} seconds"


if __name__ == "__main__":
    logger = logging.getLogger()
    logging.basicConfig(format='%(asctime)s: %(levelname)s: %(message)s')
    logging.root.setLevel(level=logging.INFO)
    logger.info("Received request.")

    start_time = datetime.datetime.now()

    os_input_dir = os.environ['INPUT_DIR']
    os_output_dir = os.environ['OUTPUT_DIR']
    os_generation_model = os.environ['GENERATION_MODEL']
    os_openai_token = os.environ['OPENAI_API']
    os_openai_base_url = os.environ.get('OPENAI_BASE_URL', "")
    os_huggingface_token = os.environ['HUGGINGFACE_API']
    os_asksage_token = os.environ['ASKSAGE_API']
    os_asksage_email = os.environ['ASKSAGE_EMAIL']
    os_niprgpt_token = os.environ['NIPRGPT_API']
    os_min_cluster = os.environ['MIN_CLUSTER']

    cluster_method = None

    use_gpu = ""
    if os.environ['USE_GPU'].lower() == "true":
        use_gpu = "--use_gpu"

    # Check if directories exist
    output_dir_tmp = os.path.join(os_output_dir, "tmp")

    if not os.path.exists(os_input_dir):
        logger.info(f"Input directory {os_input_dir} does not exist. Please terminate the process and check file paths.")

    if not os.path.exists(os_output_dir):
        logger.info(f"Creating output directory {os_output_dir}")
        os.makedirs(os_output_dir)
    if not os.path.exists(output_dir_tmp):
        os.makedirs(output_dir_tmp)
    logger.info(f"Results will be output to {os_output_dir}")


    # Customization parameters required for downstream processing
    cluster_method = os.environ['CLUSTER_METHOD'] # emergent, reference 
    question_method = os.environ['QUESTION_METHOD'] # emergent, reference, phrase, full
     

    # Run Clustering
    if os.environ['RUN_CLUSTER'].lower() == "true":
        try:
            logger.info(f"Starting clustering using {cluster_method} clustering...")
            cmd=f"python3 /code/clustering_run.py --cluster_method {cluster_method} --input_dir {os_input_dir} --output_dir {output_dir_tmp} --min_cluster {os_min_cluster}"
            subprocess.call(cmd, shell=True)
            logger.info("Clustering completed.")
            process_time = days_hours_minutes(datetime.datetime.now() - start_time)
            logger.info(f"Time taken for clustering: {process_time}")
        except Exception as e:
            traceback.logger.info_exc()
            logger.error(str(e))

    else:
        logger.info("Skipping clustering")
    
    phase_time = datetime.datetime.now()

    # Run Headline Generation
    if os.environ['RUN_HEADLINE'].lower() == "true":
        try:
            logger.info("Starting headline generation...")
            cmd=f"python3 /code/headline_run.py --run_headline --headline_model_path /data/bart_headline_generator/ --cluster_method {cluster_method} --output_dir {output_dir_tmp} {use_gpu}"
            subprocess.call(cmd, shell=True)
            logger.info("Headline generation completed.")
            process_time = days_hours_minutes(datetime.datetime.now() - phase_time)
            logger.info(f"Time taken for headline generation: {process_time}")
        except Exception as e:
            traceback.logger.info_exc()
            logger.error(str(e))
    else:
        logger.info("Skipping headline generation.")
   
    phase_time = datetime.datetime.now()

    # Run Question Generation
    if os.environ['RUN_QUESTION'].lower() == "true":
        try:
            logger.info(f"Starting question generation with {question_method} questions...")
            cmd=f"python3 /code/question_generation_run.py --cluster_method {cluster_method} --question_method {question_method} --input_phrases {os.environ['INPUT_PHRASES']} --input_questions {os.environ['INPUT_QUESTIONS']} --expand_question_model_path /data/t5-base-canard/ --duplicate_question_model_path /data/quora-roberta-base  --input_dir {output_dir_tmp} --output_dir {output_dir_tmp} --generation_model_path {os_generation_model} --openai_api_key {os_openai_token} --openai_base_url {os_openai_base_url} --huggingface_api_key {os_huggingface_token} --niprgpt_api_key {os_niprgpt_token} --asksage_api_key {os_asksage_token} --asksage_email {os_asksage_email} {use_gpu}"
            subprocess.call(cmd, shell=True)
            logger.info("Question generation completed.")
            process_time = days_hours_minutes(datetime.datetime.now() - phase_time)
            logger.info(f"Time taken for question generation: {process_time}")
        except Exception as e:
            traceback.logger.info_exc()
            logger.error(str(e))
        
    else:
        logger.info("Skipping question generation")

    phase_time = datetime.datetime.now()

    # Run Claim Extraction
    if os.environ['RUN_CLAIM'].lower() == "true":
        try:
            logger.info("Starting claim extraction...")
            cmd=f"python3 /code/claim_extraction_run.py --cluster_method {cluster_method} --question_method {question_method} --claim_model_path /data/qa_nq/ --verification_model_path /data/tanda_roberta_large_asnq_wikiqa --input_dir {output_dir_tmp} --output_dir {output_dir_tmp} {use_gpu}"
            subprocess.call(cmd, shell=True)
            logger.info("Claim extraction completed.")
            process_time = days_hours_minutes(datetime.datetime.now() - phase_time)
            logger.info(f"Time taken for claim extraction: {process_time}")
        except Exception as e:
            traceback.logger.info_exc()
            logger.error(str(e))
    else:
        logger.info("Skipping claim extraction")

    phase_time = datetime.datetime.now()

    # Run Summarization
    if os.environ['RUN_SUMMARY'].lower() == "true":
        try:
            logger.info("Starting summarization...")
            cmd=f"python3 /code/summarization_run.py --cluster_method {cluster_method} --question_method {question_method} --input_dir {output_dir_tmp} --output_dir {output_dir_tmp} --generation_model_path {os_generation_model} --openai_api_key {os_openai_token} --openai_base_url {os_openai_base_url} --huggingface_api_key {os_huggingface_token} --niprgpt_api_key {os_niprgpt_token} --asksage_api_key {os_asksage_token} --asksage_email {os_asksage_email} {use_gpu}"
            subprocess.call(cmd, shell=True)
            logger.info("Summarization completed.")
            process_time = days_hours_minutes(datetime.datetime.now() - phase_time)
            logger.info(f"Time taken for summarization: {process_time}")
        except Exception as e:
            traceback.logger.info_exc()
            logger.error(str(e))
    else:
        logger.info("Skipping summarization")

    end_time = datetime.datetime.now()
    process_time = days_hours_minutes(end_time - start_time)

    logger.info("Request complete.")
    logger.info(f"Time taken for request: {process_time}")

    serve_frontend = os.environ.get('SERVE_FRONTEND', os.environ['RUN_FRONTEND']).lower() == "true"

    # Convert to Frontend
    if os.environ['RUN_FRONTEND'].lower() == "true":
        try:
            logger.info("Starting file converstion for viewing SmartBook...")
            cmd=f"python3 /code/run_frontend.py --cluster_method {cluster_method} --question_method {question_method} --smartbook_output_dir {os_output_dir} --tmp_output_dir {output_dir_tmp} --date_groupings {os.environ['DATES']}"
            subprocess.call(cmd, shell=True)
            logger.info("Produced smartbook.pdf and smartbook.docx")
            
            # Copy GUI base
            cmd=f"cp -r frontend/www/* /var/www/html/"
            subprocess.call(cmd, shell=True)
            cmd=f"chmod 777 /var/www/html/index.html"
            subprocess.call(cmd, shell=True)

            # Copy Smartbook Files
            cmd=f"cp {output_dir_tmp}/vbcfg.json /var/www/html/vbcfg.json"
            subprocess.call(cmd, shell=True)
            cmd=f"cp -r {output_dir_tmp}/pages/* /var/www/html/pages/"
            subprocess.call(cmd, shell=True)

            logger.info("SmartBook ready to view in browser at http://127.0.0.1:8080/")

            if serve_frontend:
                serve_cmd = [
                    "python3",
                    "/code/serve_smartbook.py",
                    "--web_dir",
                    "/var/www/html",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    "80",
                ]

                if os_generation_model:
                    serve_cmd.extend(["--generation_model", os_generation_model])
                if os_openai_token:
                    serve_cmd.extend(["--openai_api_key", os_openai_token])
                if os_openai_base_url:
                    serve_cmd.extend(["--openai_base_url", os_openai_base_url])
                if os_huggingface_token:
                    serve_cmd.extend(["--huggingface_api_key", os_huggingface_token])
                if os_niprgpt_token:
                    serve_cmd.extend(["--niprgpt_api_key", os_niprgpt_token])
                if os_asksage_token:
                    serve_cmd.extend(["--asksage_api_key", os_asksage_token])
                if os_asksage_email:
                    serve_cmd.extend(["--asksage_email", os_asksage_email])
                if use_gpu:
                    serve_cmd.append("--use_gpu")

                logger.info("Starting SmartBook server with deeper-analysis support.")
                subprocess.call(serve_cmd)
            else:
                logger.info("Skipping SmartBook server startup because SERVE_FRONTEND is false.")
            
        except Exception as e:
            traceback.logger.info_exc()
            logger.error(str(e))
    else:
        logger.info("Files not converted to frontend.")
