# ARL SmartBook 2025

SmartBook is a novel task for generating situation reports: given large volumes of news data, produce a structured report with multiple hypotheses (claims) summarized and grounded (linked) to sources with factual evidence. These reports are structured as a sequence of timespans, each consisting of major events (as chapters), subdivided by strategic questions (as section headers) with their grounded summaries (as section content).

This repository holds the latest version of the [SmartBook from 2023](https://github.com/blender-nlp/SmartBook), modified for ARL usage in 2025. Changes include streamlining the startup procedures, dependencies, and requirements to utilize different GPUs and docker compose.





****

# Table of Contents
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Installation](#installation)
- [Runtime](#runtime)
- [Reference](#️reference)

****

# Architecture

<p align="center"><img src="SmartBook_architecture.png"  width="65%" height="65%"></p>

This repository contains the code and instructions to generate automated situation reports using our **SmartBook** framework.

Below are the different steps in our SmartBook framework:
1. News article clustering
2. Headline generation for the clusters
3. Strategic question generation and de-duplication
4. Question-driven claim extraction and validation
5. Grounded summarization

<p align="center"><img src="SmartBook_modules.png"  width="35%" height="35%"></p>

<br>



# Datasets

SmartBook can be used to generate analysis reports for any news scenario by providing the input domain articles.

A demonstration dataset of 100 articles is provided in this repo under `input/demo/ukraine/` with corresponding output files in `outout/demo/ukraine/` using 3 articles per cluster and the Llama 3.2 3B Instruct model. A larger dataset of 3k files is supplied in `input/ukraine-full.tar`. 

<summary>
More details about preparing a dataset can be expanded upon below. 
</summary>

<details>
To create the subdivision by date range (e.g., groupings of two-week periods), you will have to manually create an input directory for the target date range, and run the SmartBook pipeline over each set of data files.

Raw text files are included in this repo in `ukraine-full.tar` for:
- 3452 CNN news articles on the Ukraine-Russia crisis from 03-01-2022 to 04-12-22, organized into 2-week periods with between 900 - 1400 articles per date range.

The required format of input data files files is a .txt file with a unique identifier as the name, and contents:
- 1st line: article title
- 2nd line: article text
- 3rd line: date article was published in the format: 2022-03-01 (year-month-date)
- 4th line: Optional: article url. If this line is left blank or not included in the file, assume a local filepath
- 5th line: Optional: image url associated with article. 
</details>


# Installation

Below is the new and improved streamlined docker compose installation process that utilizes the new features of SmartBook Lite. The original process is detailed at the bottom of this repo. 


1. Recursively clone this repository
   ```
   git clone --recursive https://gitlab.sitcore.net/smartbook/arl-smartbook
   git submodule init
   git submodule update
   ```

2. Install Docker and Docker Compose from the command line or use Docker Desktop. Ensure the following are installed as well: `apt-get install nvidia-cuda-toolkit nvidia-docker2 nvidia-container-toolkit` 


3. Set `INPUT_DIR_PATH` and `OUTPUT_DIR_PATH` system paths to your dataset input and desired output location, e.g., in tyour `.bashrc` or in the terminal:
   ```
   export INPUT_DIR_PATH=/home/slukin/smartbook/arl-smartbook/input/
   export OUTPUT_DIR_PATH=/home/slukin/smartbook/arl-smartbook/output/
   ```

   Enable write permissions to the output directory:
   ```
   chmod 777 <path to output_dir>
   ```

4. Ensure GPU configuration within `docker-compose.yaml` if using local models. A default configuration is supplied in `docker-compose.yaml`, however you may need to adjust. See details for other settings. 
   <details>
   This setting depends on the docker and nvidia package version. For Docker version 27.5.1:

   ```
   runtime: nvidia
   ```

   For Docker version 28.4.0, replace the above default with:
   ```
   deploy:
      resources:
      reservations:
         devices:
            - driver: nvidia
            count: all # or specify device_ids: ['0']
            capabilities: [gpu]
   ```                  
   </details>


5. Select a Large Language Model to use for the question generation and summarization. You may change the model within `docker-compose.yaml` to choose from the following API's: HuggingFace, AskSage, NIPRGPT, OpenAI. 
   <details>

   #### > HuggingFace

   SmartBook Lite has been tested on the following ARL equipment:
   - 2 Tesla P100's 16GB VRAM - NVIDIA-SMI 575.57.08, Driver Version: 575.57.08, CUDA Version: 12.9. LLM: meta-llama/Llama-3.2-3B-Instruct
   - 1 NVIDIA RTX P6000 96GB VRAM - NVIDIA-SMI 570.169, Driver Version: 570.169, CUDA Version: 12.8. LLM: meta-llama/Llama-3.1-8B-Instruct

   In `docker-compose.yaml`, edit the following variables:
   - Set `HUGGINGFACE_API` to your HuggingFace API token. Leave the other "API" variables blank.
   - Set `GENERATION_MODEL` to the model is the full name, e.g., `meta-llama/Llama-3.2-1B-Instruct`, which can be extracted from the url, e.g., `https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct`

   Assumptions: SmartBook requires internet access to pull down the model for the first time. You can download them locally to `~/.cache/huggingface/hub` and use them in the docker container.

   #### > AskSage

   In `docker-compose.yaml`, edit the following variables:
   - Set `ASKSAGE_API` to your AskSage API token. Leave the other "API" variables blank.
   - Set `ASKSAGE_EMAIL` to your AskSage account email address.
   - Set `GENERATION_MODEL` to the model is the full name, e.g., `google-gemini-2.5-pro`, which you can obtain by retrieving the models after creating an AskSageClient: `client.get_models()`

   Assumptions: SmartBook requires internet access to connect to the API.


   #### > NIPRGPT

   In `docker-compose.yaml`, edit the following variables:
   - Set `NIPRGPT_API` to your NIPRGPT API token. Leave the other "API" variables blank.
   - Set `GENERATION_MODEL` to the model is the full name, e.g., `Gemini 1.5 Pro`, which are listed at `https://api.niprgpt.mil/v1/models`

   Assumptions: SmartBook requires internet access to connect to the API.

   #### > OpenAI

   In `docker-compose.yaml`, edit the following variables:
   - Set `OPENAI_API` to your OpenAI API token. Leave the other "API" variables blank.
   - Optional: set `OPENAI_BASE_URL` to an OpenAI-compatible endpoint such as `http://host.docker.internal:8000/v1` or `http://127.0.0.1:8000/v1`
   - Set `GENERATION_MODEL` to the model is the full name, e.g., `gpt-4`, which are listed at `https://platform.openai.com/docs/models`

   Assumptions: SmartBook requires internet access to connect to the API unless `OPENAI_BASE_URL` points to a locally hosted OpenAI-compatible server. For local servers that do not enforce authentication, `OPENAI_API` may be set to any non-empty placeholder value.
   </details>

6. Build the docker container from the `arl-smartbook` directory
   ```
   docker compose build
   ```
   **Note:** Building the docker container requires an internet connection. Two alternate requirements files are supplied depending on the version of torch required for compatability with the CUDA version. Change the file needed in `Dockerfile` prior to running this step. 


# Runtime 

The SmartBook backend runs with:
```
docker compose up
```

This will automatically call all five processes to create the SmartBook using the variables defined. Compiled reports in `.pdf` and `.docx` will be written to `output_dir`, and a webpage made available to run with nginx.

To run locally without Docker, use:
```
python code/run_local_pipeline.py --input_dir <input_dir> --output_dir <output_dir> --generation_model <model_name> --openai_base_url http://127.0.0.1:8000/v1 --openai_api_key dummy --use_gpu
```
This path expects the local pipeline models to exist under `models/` and works with any OpenAI-compatible server you host locally.

To serve the published SmartBook with the new deeper-analysis UI enabled, run:
```
python code/serve_smartbook.py --web_dir <output_dir>/web --openai_base_url http://127.0.0.1:8000/v1 --openai_api_key dummy --generation_model <model_name>
```
This server hosts the static SmartBook and exposes `/api/deeper-analysis`, which keeps provider credentials on the server side while the UI asks follow-on questions against the current report section.


<summary>
You may change any of the following parameters within `docker-compose.yaml`:
</summary>

<details>

- If you only want to run part of the pipeline, edit the variables: `RUN_CLUSTER`, `RUN_HEADLINE`, `RUN_QUESTION`, `RUN_CLAIM`, `RUN_SUMMARY`, `RUN_FRONTEND` in `docker-compose.yaml` to `True` to run the process, or `False` to skip it. If skipping processes, ensure that the output files required by subsequent steps have been generated and are placed in the output directory. 
- For clustering, you may edit `MIN_CLUSTER` to determine the minimum number of documents in a cluster before pruning. For 100 documents, requiring at least 4 articles per cluster may only yield 1 or 2 clusters, so you may prefer to set a threshold of 3. 
- For clustering, you may set the cluster creation method in `CLUSTER_METHOD`. "Emergent" is the default SmartBook configuration. "Reference" will search for a document called 'reference_document.txt' and create additional clusters from this. 
- For question generation, you may set the way questions are created in `QUESTION_METHOD`. "Emergent" is the default SmartBook configuration. "Reference" will search for a document called 'reference_document.txt' and use these keywords as context for the question generation. "input_phrases" and "input_questions" will use the `INPUT_PHRASES` and `INPUT_QUESTIONS` variables in the docker compose file.
- `USE_GPU` can be set to True or False
- `DATES` can be set to control the date chapters, e.g., `DATES="March 1 -- March 14, 2022"`
- `SERVE_FRONTEND` can be set to `True` to keep the container alive after generation and serve the SmartBook UI with deeper-analysis support on port 8080
</details>



# References

```
@article{reddy2023smartbook,
  title={SmartBook: AI-Assisted Situation Report Generation},
  author={Reddy, Revanth Gangi and Fung, Yi R and Zeng, Qi and Li, Manling and Wang, Ziqi and Sullivan, Paul and others},
  journal={arXiv preprint arXiv:2303.14337},
  year={2023}
}
```

```
@inproceedings{reddy2022zero,
  title={A Zero-Shot Claim Detection Framework using Question Answering},
  author={Reddy, Revanth Gangi and Chinthakindi, Sai Chetan and Fung, Yi R and Small, Kevin and Ji, Heng},
  booktitle={Proceedings of the 29th International Conference on Computational Linguistics},
  pages={6927--6933},
  year={2022}
}
```

<summary>
Despite following the original SmartBook instructions, some changes were required to the torch and CUDA versions to run the code on available ARL hardware. The instructions below are replicated from the original installation with modifications to support the available ARL hardware.
</summary>

<details>

### Clustering Installation and Runtime

The clustering approach is based on Agglomerative clustering over TF-IDF features. 

Below are the steps to run the clustering code:

- Pull the docker container: 
```
docker pull blendernlp/covid-claim-radar:revanth3_clustering_v1
```
- Set the input and output dir paths and lace your data in the `INPUT_DIR_PATH`:
```
export INPUT_DIR_PATH=path to input_dir
export OUTPUT_DIR_PATH=path to output_dir
```
- Run the clustering code with by pointing to the input and output directory paths
```
docker run  --rm -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ -t blendernlp/covid-claim-radar:revanth3_clustering_v1
```
- The clustering code takes the below two arguments:
    - *MAX_FEATURES* (default=3000): Number of features to use for the TF_IDF Vectorizer. Increasing this will increase the number of clusters.
    - *DISTANCE_THRESHOLD* (default=1.25): Distance between the clustering before considering to merge them. Decreasing this will lower the number of clusters.
To run the clustering code with custom parameters, you can pass these as environment variables
```
docker run  --rm -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ --env MAX_FEATURES=2500 --env DISTANCE_THRESHOLD=1.3 -t revanth3:clustering_v1
```

The code generates a file `output_clusters.json` in the output directory: `output_dir`

**Note**: There is a post-processing step to prune those clusters which contain less than 4 items 


### Headline Generation Installation and Runtime

The Headline Generator creates a short headline for each cluster.

**Note**: The headline generator requires a GPU to run.

Below are the steps to run the headline generator code:
- The original docker image (blendernlp/covid-claim-radar:revanth3_headline_generator_v1) is not compatible with ARL GPU hardware. This image must be rebuilt: 
```
cd headline
docker build -t blendernlp/covid-claim-radar:revanth3_headline_generator_source .
```

- Set the input and output dir paths:
```
export INPUT_DIR_PATH=path to output_dir
export OUTPUT_DIR_PATH=path to output_dir
```
- Run the headline generator code:
```
docker run  --rm --gpus all -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ -t blendernlp/covid-claim-radar:revanth3_headline_generator_source
```

The above code takes as input the previously generated `output_clusters.json` and generates the headline output `output_headline.json` in `output_dir`.




### Identifying Strategic Questions Installation and Runtime

**Note**: The questions are generated using GPT-3 or Llama2. If you do not provide an OpenAI API key, it will default to using Llama2.

Below are the steps to run the strategic question generator code:
- Pull the docker container: 
```
docker pull blendernlp/covid-claim-radar:revanth3_question_v1
```
- Set the input and output dir paths:
```
export INPUT_DIR_PATH=path to output_dir
export OUTPUT_DIR_PATH=path to output_dir
```
- Run the headline generator code:
```
docker run  --rm --gpus all -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ --env OPENAI_KEY=<openai_key_here> -t blendernlp/covid-claim-radar:revanth3_question_v1
```

The above code takes as input the previously generated `output_headline.json` and generates the question output `output_questions.json` in `output_dir`.

 
### Claim Extraction and Validation Installation and Runtime

The claim extraction module is based on our previous work: [A Zero-Shot Claim Detection Framework Using Question Answering](https://aclanthology.org/2022.coling-1.603/)

**Note:** The claim extraction and validation module requires a GPU to run.

Below are the steps to run the claim extraction and verification code:
- The original docker image (blendernlp/covid-claim-radar:revanth3_claim_extraction_v1) is not compatible with ARL GPU hardware. This image must be rebuilt: 
```
cd claim_extraction
docker build -t blendernlp/covid-claim-radar:revanth3_claim_extraction_source .
```

- Set the input and output dir paths:
```
export INPUT_DIR_PATH=path to output_dir
export OUTPUT_DIR_PATH=path to output_dir
```
- The claim extraction code has two options: 
    - *Running with the same corpus*: This option uses the cluster's articles as the corpurs to extract claims from
    ```
    docker run  --rm --gpus all -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ -t blendernlp/covid-claim-radar:revanth3_claim_extraction_source
    ```
    - *Running with an expanded corpus*: Additionally, the code provides an option to get an expanded set of news articles by search google news with the cluster headline as the query. <br><br> **Note:** You need to subscribe to [SerpAPI](https://serpapi.com/) to be able to search Google News. Additionally you'll need to provide `start_date` and `end_date` parameters (in *yyyy-mm-dd* string format) to define which timeperiod you want these expanded news articles from. 
    ```
    docker run  --rm --gpus all -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ --env SERPAPI_KEY=<serpapi_key_here> --env START_DATE=<start_date_here> --env END_DATE=<end_date_here> -t blendernlp/covid-claim-radar:revanth3_claim_extraction_source
    ```

The above code takes as input the previously generated `output_questions.json` and generates the claim output `output_claims.json` in `output_dir`.


### Grounded Summarization Installation and Runtime

**Note**: The questions are generated using GPT-3 or Llama2. If you do not provide an OpenAI API key, it will default to using Llama2.

Below are the steps to run the summarization  code:
- Pull the docker container: 
```
docker pull blendernlp/covid-claim-radar:revanth3_summarization_v1
```
- Set the input and output dir paths:
```
export INPUT_DIR_PATH=path to output_dir
export OUTPUT_DIR_PATH=path to output_dir
```
- Run the headline generator code:
```
docker run  --rm --gpus all -v ${INPUT_DIR_PATH}:/var/spool/input/ -v ${OUTPUT_DIR_PATH}:/var/spool/output/ --env OPENAI_KEY=<openai_key_here> -t blendernlp/covid-claim-radar:revanth3_summarization_v1
```

The above code takes as input the previously generated `output_claims.json` and generates the summary output `output_summaries.json` in `output_dir`.
</details>
