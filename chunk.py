import os
import io
import re
import json
import unicodedata
import logging

from dotenv import load_dotenv
import boto3
from pinecone import Pinecone
from docx import Document as DocxDocument
from pptx import Presentation
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify
from langchain.text_splitter import RecursiveCharacterTextSplitter
from unstructured.partition.pdf import partition_pdf
from openai import OpenAI
import base64

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

PINECONE_API_KEY     = os.getenv("PINECONE_API_KEY")
PINECONE_ENVIRONMENT = os.getenv("PINECONE_ENVIRONMENT")
DEFAULT_INDEX_NAME   = "rag-sam-test"
DEFAULT_NAMESPACE    = "default"

CHAR_CHUNK = 20000
OVERLAP    = 2000
BATCH_SIZE = 50


pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENVIRONMENT)
s3 = boto3.client("s3")
client = OpenAI()
app = Flask(__name__)

def call_gpt4o_vision(image_bytes, prompt, model: str = "gpt-4o"):
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    image_url = f"data:image/jpeg;base64,{image_base64}"
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}}
                ]
            }
        ],
        max_tokens=2000
    )
    return response.choices[0].message.content

def extract_enhanced_table_analysis_with_vision(image_bytes):
    """
    Extract comprehensive table analysis including headers, structure, and metadata.
    Enhanced to always extract row-by-row structured data as JSON if a table is present.
    Also explicitly extract lists as structured JSON/Markdown/HTML if present.
    """
    prompt = (
        "Analyze the image and extract ONLY one of the following:\n"
    "1. Structured data as JSON (tables, key-value pairs, lists).\n"
    "2. Plain text if no structured data is found.\n\n"

    "Rules:\n"
    "- Do NOT return any explanations, messages, or comments.\n"
    "- Do NOT return markdown formatting (no ```json or similar).\n"
    "- Do NOT say 'nothing found', 'unable to extract', or anything else.\n"
    "- If nothing can be extracted, return an empty string — literally nothing.\n\n"

    "Formatting instructions for structured data:\n"
    "- Return an array of JSON objects, one per row.\n"
    "- For multi-column tables, use headers as keys and extract each row as an object.\n"
    "- For multi-line cells, combine lines with '\\n'.\n"
    "- Bullet points can be semicolon-separated or arrays.\n"
    "- If no headers exist, infer them from context.\n"
    "- Empty cells should be empty strings \"\" or null.\n\n"

    "Return ONLY the extracted JSON or text. Nothing else."
    )
    try:
        result = call_gpt4o_vision(image_bytes, prompt)
        return result
    except Exception as e:
        print(f"[ERROR] Enhanced vision analysis failed: {e}")
        return "Analysis failed"

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHAR_CHUNK,
    chunk_overlap=OVERLAP,
    separators=["\n\n", "\n", " ", ""],
)

def sanitize_id(key: str) -> str:
    ascii_key = unicodedata.normalize("NFKD", key).encode("ascii", "ignore").decode("ascii")
    ascii_key = ascii_key.replace("/", "_").replace(" ", "_")
    return re.sub(r"[^A-Za-z0-9_-]", "_", ascii_key)

def extract_ppt_slides(file_content: bytes) -> list:
    try:
        prs = Presentation(io.BytesIO(file_content))
        slides = []
        for i, slide in enumerate(prs.slides, start=1):
            parts = []
            for shape in slide.shapes:
                if not shape.has_text_frame:
                    continue
                for para in shape.text_frame.paragraphs:
                    t = para.text.strip()
                    if t:
                        parts.append(t)
            text = "\n".join(parts)
            if text:
                slides.append((i, text))
        return slides
    except Exception as e:
        logging.error(f"PPT parsing error: {e}")
        return []

def stream_s3_texts(bucket: str, prefix: str = ""):
    logging.info(f"Listing objects in s3://{bucket}/{prefix}")
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            logging.info(f"Found S3 object: {key}")

            try:
                resp = s3.get_object(Bucket=bucket, Key=key)
                raw = resp["Body"].read()
            except Exception as e:
                logging.error(f"Error fetching {key}: {e}")
                continue

            lower = key.lower()
            
            if lower.endswith(".docx"):
                logging.info(f"Processing DOCX: {key}")
                doc = DocxDocument(io.BytesIO(raw))
                text = "\n".join(p.text for p in doc.paragraphs)
                yield key, text, "document"

            
            elif lower.endswith((".pptx", ".ppt")):
                logging.info(f"Processing PPT: {key}")
                for slide_num, slide_text in extract_ppt_slides(raw):
                    yield f"{key}#slide-{slide_num}", slide_text, "slide"

            
            elif lower.endswith((".html", ".htm")):
                logging.info(f"Processing HTML: {key}")
                soup = BeautifulSoup(raw.decode("utf-8", "ignore"), "lxml")
                yield key, soup.get_text(separator="\n"), "document"

           
            elif lower.endswith(".pdf"):
                logging.info(f"Processing PDF: {key}")
                try:
                    elements = partition_pdf(
                        file=io.BytesIO(raw),
                        strategy="hi_res",
                        infer_table_structure=True,
                        extract_images_in_pdf=True
                        #hi_res_model_name="yolox"
                    )
                except Exception as e:
                    logging.error(f"Unstructured PDF error for {key}: {e}")
                    continue

                text_parts = []
                table_count = 0
                for el in elements:
                    if el.category == "Table":
                        table_count += 1
                        html = getattr(el.metadata, "text_as_html", "")
                        rows = []
                        if html:
                            soup = BeautifulSoup(html, "html.parser")
                            for tr in soup.find_all("tr"):
                                cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
                                if cells:
                                    rows.append(cells)
                        elif el.text:
                            rows = [[el.text.strip()]]
                        table_text = json.dumps(rows)
                        yield f"{key}#table-{table_count}", table_text, "table"
                    elif el.category == 'Image':
                        logging.info(el.metadata.image_path)
                        with open(el.metadata.image_path,'rb') as img_file:
                            open_ai_text=extract_enhanced_table_analysis_with_vision(img_file.read())
                            if open_ai_text:
                                text_parts.append(open_ai_text)
                    else:
                        if el.text:
                            text_parts.append(el.text.strip())

                if text_parts:
                    full_text = "\n".join(text_parts)
                    yield key, full_text, "document"

            
            else:
                ct = resp.get("ContentType", "")
                if ct.startswith("text/"):
                    logging.info(f"Processing TEXT: {key}")
                    yield key, raw.decode("utf-8", "ignore"), "document"
                else:
                    logging.info(f"Skipping unsupported type: {key}")

def ingest_bucket(bucket: str, prefix: str, index_name: str, namespace: str):
    index = pc.Index(index_name)
    batch = []
    total_records = 0
    tables_upserted = 0

    logging.info(f"Starting ingest to Pinecone '{index_name}/{namespace}'")
    for key, content, ctype in stream_s3_texts(bucket, prefix):
        base_id = sanitize_id(key)
        rec = None

        if ctype == "slide":
            src, num = key.split("#slide-") if "#slide-" in key else (key, "1")
            rec = {
                "_id": base_id,
                "text": content,
                "source_file": src,
                "slide_number": num,
                "content_type": "slide"
            }
            batch.append(rec)
            total_records += 1

        elif ctype == "table":
            tables_upserted += 1
            src, num = key.split("#table-")
            rec = {
                "_id": base_id,
                "text": content,
                "source_file": src,
                "table_number": num,
                "content_type": "table"
            }
            batch.append(rec)
            total_records += 1

        else:  
            chunks = text_splitter.split_text(content)
            for i, chunk in enumerate(chunks, start=1):
                rec = {
                    "_id": f"{base_id}_{i}",
                    "text": chunk,
                    "source_file": key,
                    "chunk_number": str(i),
                    "content_type": "document"
                }
                batch.append(rec)
                total_records += 1

        if len(batch) >= BATCH_SIZE:
            logging.info(f"Upserting batch of {len(batch)} records...")
            index.upsert_records(namespace, batch)
            batch.clear()

    if batch:
        logging.info(f"Upserting final batch of {len(batch)} records...")
        index.upsert_records(namespace, batch)
        batch.clear()

    logging.info(f"Finished ingest. Total records: {total_records}, Tables upserted: {tables_upserted}")
    return total_records, tables_upserted



@app.route("/connectors", methods=["POST"])
def add_connector():
    data       = request.get_json() or {}
    bucket     = data.get("bucket")
    prefix     = data.get("prefix", "")
    index_name = data.get("index", DEFAULT_INDEX_NAME)
    namespace  = data.get("namespace", DEFAULT_NAMESPACE)

    if not bucket:
        return jsonify({"error": "Missing 'bucket' parameter"}), 400

    try:
        total, tables = ingest_bucket(bucket, prefix, index_name, namespace)
        return jsonify({
            "message": f"Ingested {total} records into '{index_name}/{namespace}'.",
            "tables_upserted": tables,
            "bucket": bucket,
            "prefix": prefix
        }), 200
    except Exception as e:
        logging.error(f"Ingestion error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "up", "port": os.getenv("PORT", "5003")}), 200

if __name__ == "__main__":
    for rule in app.url_map.iter_rules():
        logging.info(f"{rule.rule} → {','.join(sorted(rule.methods))}")
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5003)), debug=True)
