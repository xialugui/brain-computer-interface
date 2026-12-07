import glob

from pypdf import PdfReader

matches = glob.glob("src/brain_computer_interface/eeg-fnirs/*.pdf")
print("pdf:", matches)
reader = PdfReader(matches[0])
text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
open("_paper.txt", "w", encoding="utf-8").write(text)
print("pages:", len(reader.pages), "| chars:", len(text))
