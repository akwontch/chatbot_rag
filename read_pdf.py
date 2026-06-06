import os
from pypdf import PdfReader

DATA_PATH = "data/"

for file in os.listdir(DATA_PATH):
    if file.endswith(".pdf"):
        print(f"\n📄 Lecture : {file}")

        reader = PdfReader(os.path.join(DATA_PATH, file))
        text = ""

        for page in reader.pages:
            text += page.extract_text()

        print(text[:500])