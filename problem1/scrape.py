import requests
from bs4 import BeautifulSoup
import PyPDF2
import io
import re
import os
from urllib.parse import urljoin, urlparse
import time
import nltk
from nltk.tokenize import word_tokenize

# Download necessary NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

START_URL = "https://iitj.ac.in/"
DOMAIN = "iitj.ac.in"
MAX_PAGES = 100

visited_urls = set()
urls_to_visit = [START_URL]
corpus_file = "corpus.txt"

def is_valid_url(url):
    parsed = urlparse(url)
    return bool(parsed.netloc) and DOMAIN in parsed.netloc

def extract_text_from_html(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    # Remove script and style elements
    for script_or_style in soup(["script", "style", "header", "footer", "nav"]):
        script_or_style.extract()
    text = soup.get_text(separator=' ')
    return text

def extract_text_from_pdf(pdf_content):
    text = ""
    try:
        reader = PyPDF2.PdfReader(io.BytesIO(pdf_content))
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + " "
    except Exception as e:
        print(f"Error parsing PDF: {e}")
    return text

def clean_and_tokenize(text):
    # Remove non-ASCII to filter out most non-English text easily
    text = "".join(c for c in text if ord(c) < 128)
    # Lowercase
    text = text.lower()
    # Tokenize
    tokens = word_tokenize(text)
    # Remove punctuation and non-textual (keep only alphabetic)
    tokens = [word for word in tokens if word.isalpha()]
    return tokens

# clear corpus
with open(corpus_file, "w", encoding="utf-8") as f:
    f.write("")

pages_scraped = 0
total_tokens = 0

while urls_to_visit and pages_scraped < MAX_PAGES:
    current_url = urls_to_visit.pop(0)
    
    if current_url in visited_urls:
        continue
        
    print(f"[{pages_scraped+1}/{MAX_PAGES}] Scraping: {current_url}")
    visited_urls.add(current_url)
    
    try:
        # Some simple headers
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        response = requests.get(current_url, headers=headers, timeout=10)
        
        if response.status_code != 200:
            continue
            
        content_type = response.headers.get('Content-Type', '').lower()
        extracted_text = ""
        
        if 'application/pdf' in content_type or current_url.lower().endswith('.pdf'):
            extracted_text = extract_text_from_pdf(response.content)
        elif 'text/html' in content_type:
            extracted_text = extract_text_from_html(response.content)
            # Find more links
            soup = BeautifulSoup(response.content, 'html.parser')
            for a_tag in soup.find_all('a', href=True):
                href = a_tag['href']
                full_url = urljoin(current_url, href)
                # Remove fragment
                full_url = full_url.split('#')[0]
                if is_valid_url(full_url) and full_url not in visited_urls:
                    urls_to_visit.append(full_url)
        else:
            continue
            
        if extracted_text.strip():
            tokens = clean_and_tokenize(extracted_text)
            if tokens:
                total_tokens += len(tokens)
                with open(corpus_file, "a", encoding="utf-8") as f:
                    f.write(" ".join(tokens) + "\n")
                pages_scraped += 1
                
    except Exception as e:
        print(f"Error scraping {current_url}: {e}")
    
    time.sleep(0.1) # Be somewhat polite

print(f"Scraping completed. Extracted {total_tokens} tokens across {pages_scraped} documents.")
