FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04


######################################
# Installing required system packages
######################################
RUN apt update -y && \
    apt install software-properties-common -y && \
    add-apt-repository ppa:deadsnakes/ppa -y && \
    apt install -y git \
    curl \
    wget \
    vim \
    nginx  \
    supervisor \
    nginx\
    gcc \
    g++ \
    python3-dev \
    python3-pip

RUN wget https://github.com/git-lfs/git-lfs/releases/download/v2.9.0/git-lfs-linux-amd64-v2.9.0.tar.gz && \
    tar -xf git-lfs-linux-amd64-v2.9.0.tar.gz && \
    chmod 755 install.sh && \
    ./install.sh && \
    git lfs install 


######################################
# Clone required data dependencies
######################################

RUN mkdir /data/
WORKDIR /data

# headline
RUN git clone https://huggingface.co/gangiswag/bart_headline_generator

# question generation
RUN git clone https://huggingface.co/navteca/quora-roberta-base
RUN git clone https://huggingface.co/castorini/t5-base-canard

# claim extraction
RUN git clone https://huggingface.co/gangiswag/tanda_roberta_large_asnq_wikiqa
RUN git clone https://huggingface.co/gangiswag/qa_nq


######################################
# Install required python packages
######################################

COPY requirements.txt .
RUN pip install -r requirements.txt
RUN pip install pip_system_certs

RUN python3 -m nltk.downloader punkt 
RUN python3 -m nltk.downloader punkt_tab 
RUN python3 -m nltk.downloader stopwords 
RUN python3 -m spacy download en_core_web_sm


######################################
# Copy the code
######################################

COPY code/ /code/
COPY frontend/ /frontend/
WORKDIR /

EXPOSE 8080
