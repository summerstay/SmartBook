import glob
import os
import json
from nltk import word_tokenize
from copy import deepcopy
import re
# import spacy
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import linear_kernel
import numpy as np
from sklearn.neighbors import NearestCentroid
import argparse
import ast
from tqdm import tqdm

def process_text(text, stop_words):
    text = text.replace('\\xe2\\x80\\x9c', '"')
    text = text.replace('\\xe2\\x80\\x9d', '"')
    text = text.replace('\\xe2\\x80\\x98', "'")
    text = text.replace('\\xe2\\x80\\x99', "'")
    text = text.replace('\u201c', '"')
    text = text.replace('\u201d', '"')
    text = text.replace('\u2019', "'")
    text = text.replace('\\xc2\\xa0', " ")
    text = text.replace('\\"', '\"')
    text = text.replace("\\'", "\'")
    text = text.replace("\\xe2\\x80\\x94", "-")
    text = text.replace("\\xe2\\x80\\x93", "-")
    try:
        text = json.loads(json.dumps(text.encode('utf-8').decode('unicode_escape').encode("ascii", "ignore").decode())).strip()
    except:
        print("Error processing file")
    text = re.sub(r'[ \t\r]*\n\n+[ \t\r]*', '\n\n', text)
    text = re.sub(r'[\t \r]+', ' ', text)
    text = "\n\n".join(re.split(r'\n\n+', text))

    sanitized_text = text

    text = text.replace("[^a-zA-Z#]", " ").lower()
    text = " ".join([i for i in text.split() if i not in stop_words])

    return text, sanitized_text

def run_clustering_emergent(args):
    documents = list()
    fpaths = glob.glob(os.path.join(args.input_dir, "*.txt"))
    stop_words = stopwords.words("english")
    print("Processing ", len(fpaths), " documents in ", args.input_dir)
    for fpath in tqdm(fpaths):
        fname = os.path.basename(fpath)

        # skip custom questions for clustering; these files could be placed outside the document folder
        if "input_questions" in fname:
            continue

        # skip custom questions for clustering; these files could be placed outside the document folder
        if "reference_document" in fname:
            continue

        with open(fpath, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        text, sanitized_text = process_text(lines[1], stop_words)
        title = lines[0]

        document = dict()
        document["id"] = fname
        document["text"] = text
        document["original_text"] = sanitized_text
        document["title"] = title.replace("\n", "")
        document["datePublished"] = lines[2].replace("\n", "")

        # Check for a url
        if len(lines) > 3: 
            if "http" in lines[3]:
                document["url"] = lines[3].replace("\n", "")
            # If the line exists, but it's not a real url, assign a local filepath
            else:
                localpath = fpath.replace(f"/var/spool/input", os.environ['LOCAL_INPUT_DIR'])
                document["url"] = f"file://{localpath}"

        # Otherwise, assign a local filepath
        else:
            localpath = fpath.replace(f"/var/spool/input", os.environ['LOCAL_INPUT_DIR'])
            document["url"] = f"file://{localpath}"

        # Check for an image path
        if len(lines) > 4: 
            document["image"] = lines[4].replace("\n", "")
        else: 
            document["image"] = ""
        
        documents.append(deepcopy(document))    

    texts = [item["text"] for item in documents]
    vectorizer_text = TfidfVectorizer(
        stop_words=stop_words,
        max_features=args.max_features,
        max_df=0.5,
        use_idf=True,
        ngram_range=(1, 3),
    )
    print("Featurizing text")
    X_text = vectorizer_text.fit_transform(texts)

    print("Running Clustering")
    clustering_text = AgglomerativeClustering(
        distance_threshold=args.distance_threshold, n_clusters=None
    ).fit(X_text.toarray())
    y_text = clustering_text.labels_

    clf = NearestCentroid()
    clf.fit(X_text, y_text)
    print("Clustering done")

    X_text_list = [list(x_feature) for x_feature in X_text]
    centroids_list = [list(centroid_feature) for centroid_feature in clf.centroids_]

    centroid_indices = [(i in centroids_list) for i in X_text_list]
    output = dict()

    for item, cluster_id, is_centroid in zip(documents, y_text, centroid_indices):
        if is_centroid:
            if str(cluster_id) not in output:
                output[str(cluster_id)] = dict()
                output[str(cluster_id)]["cluster_articles"] = list()
            output[str(cluster_id)]["cluster_articles"].append(item)

    for item, cluster_id in zip(documents, y_text):
        if not is_centroid:
            if str(cluster_id) not in output:
                output[str(cluster_id)] = dict()
                output[str(cluster_id)]["cluster_articles"] = list()
            output[str(cluster_id)]["cluster_articles"].append(item)

    print("Num Clusters found: ", len(output))

    final_clusters = dict()
    for key in output:
        if len(output[key]["cluster_articles"]) >= args.min_cluster:
            final_clusters[key] = deepcopy(output[key])

    print("Num Clusters left after pruning: ", len(final_clusters))
    return final_clusters


def run_clustering_reference(args):
    documents = list()
    reference_text = ""
    fpaths = glob.glob(os.path.join(args.input_dir, "*.txt"))
    stop_words = stopwords.words("english")
    print("Processing ", len(fpaths), " documents in ", args.input_dir)
    for fpath in tqdm(fpaths):
        fname = os.path.basename(fpath)

        # skip custom questions for clustering; these files could be placed outside the document folder
        if "input_questions" in fname:
            continue

        with open(fpath, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        # Find the reference document
        if "reference_document" in fname:
            reference_text = lines
            continue

        text, sanitized_text = process_text(lines[1], stop_words)
        title = lines[0]
        
        document = dict()
        document["id"] = fname
        document["text"] = text
        document["original_text"] = sanitized_text
        document["title"] = title.replace("\n", "")
        document["datePublished"] = lines[2].replace("\n", "")

        # Check for a url
        if len(lines) > 3: 
            if "http" in lines[3]:
                document["url"] = lines[3].replace("\n", "")
            # If the line exists, but it's not a real url, assign a local filepath
            else:
                localpath = fpath.replace(f"/var/spool/input", os.environ['LOCAL_INPUT_DIR'])
                document["url"] = f"file://{localpath}"

        # Otherwise, assign a local filepath
        else:
            localpath = fpath.replace(f"/var/spool/input", os.environ['LOCAL_INPUT_DIR'])
            document["url"] = f"file://{localpath}"

        # Check for an image path
        if len(lines) > 4: 
            document["image"] = lines[4].replace("\n", "")
        else: 
            document["image"] = ""

        documents.append(deepcopy(document))   


    texts = [item["text"] for item in documents]
    vectorizer_text = TfidfVectorizer(
        stop_words=stop_words,
        max_features=args.max_features,
        max_df=0.5,
        use_idf=True,
        ngram_range=(1, 3),
    )
    print("Featurizing text")
    X_text = vectorizer_text.fit_transform(texts)

    print("Running Clustering")
    clustering_text = AgglomerativeClustering(
        distance_threshold=args.distance_threshold, n_clusters=None
    ).fit(X_text.toarray())
    y_text = clustering_text.labels_

    clf = NearestCentroid()
    clf.fit(X_text, y_text)
    print("Clustering done")

    X_text_list = [list(x_feature) for x_feature in X_text]
    centroids_list = [list(centroid_feature) for centroid_feature in clf.centroids_]

    centroid_indices = [(i in centroids_list) for i in X_text_list]
    output = dict()

    for item, cluster_id, is_centroid in zip(documents, y_text, centroid_indices):
        if is_centroid:
            if str(cluster_id) not in output:
                output[str(cluster_id)] = dict()
                output[str(cluster_id)]["cluster_articles"] = list()
            output[str(cluster_id)]["cluster_articles"].append(item)

    for item, cluster_id in zip(documents, y_text):
        if not is_centroid:
            if str(cluster_id) not in output:
                output[str(cluster_id)] = dict()
                output[str(cluster_id)]["cluster_articles"] = list()
            output[str(cluster_id)]["cluster_articles"].append(item)

    print("Num Clusters found: ", len(output))

    final_clusters = dict()
    for key in output:
        if len(output[key]["cluster_articles"]) >= args.min_cluster:
            final_clusters[key] = deepcopy(output[key])

    print("Num Clusters left after pruning: ", len(final_clusters))

    # Reference clusters
    print("Creating reference clusters")
    print(reference_text)
    reference_num = 1
    for reference_line in reference_text:
        ref_key = f"ref_{reference_num}"
        reference_line = reference_line.replace("\n","")
        if len(reference_line) == 0: continue
        search_term_vector = vectorizer_text.transform([reference_line])
        cosine_similarities = linear_kernel(X_text, search_term_vector).flatten()

        threshold = 0.1
        index = 0
        for score in cosine_similarities:
            if score >= threshold:
                if ref_key not in output:
                    output[ref_key] = dict()
                    output[ref_key]["cluster_articles"] = list()
                    output[ref_key]["reference_text"] = reference_line
                output[ref_key]["cluster_articles"].append(documents[index])
            index += 1

        # if any articles met the threshold for inclusion in the cluster
        if ref_key in output: 
            final_clusters[ref_key] = deepcopy(output[ref_key])
            reference_num += 1

    print("Num Clusters left after pruning and with reference: ", len(final_clusters))

    return final_clusters

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Parser')
    parser.add_argument("--input_dir", type=str, help="path to input directory")
    parser.add_argument("--output_dir", type=str, help="path to output directory")
    parser.add_argument("--cluster_method", type=str, help="cluster style")
    parser.add_argument("--max_features", type=int, default=3000, help="max features to use for TF_IDF vectorizer")
    parser.add_argument("--distance_threshold", type=float, default=1.25, help="distance threshold to control number of clusters")
    parser.add_argument("--min_cluster", type=int, default=4, help="the minimum number of articles to maintain a cluster during pruning")

    args = parser.parse_args()

    if "emergent" in args.cluster_method:
        clusters = run_clustering_emergent(args)
    elif "reference" in args.cluster_method:
        clusters = run_clustering_reference(args)

    json.dump(clusters, open(os.path.join(args.output_dir, f"output_clusters_{args.cluster_method}.json"), "w"), indent=4)
