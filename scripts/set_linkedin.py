"""Set your LinkedIn URL everywhere in one go:   python scripts/set_linkedin.py https://www.linkedin.com/in/your-handle"""
import sys
from pathlib import Path

PLACEHOLDER = "https://www.linkedin.com/in/REPLACE-WITH-YOUR-HANDLE"
if len(sys.argv) != 2 or not sys.argv[1].startswith("https://"):
    sys.exit("Usage: python scripts/set_linkedin.py https://www.linkedin.com/in/your-handle")
root = Path(__file__).resolve().parent.parent
changed = 0
for f in [root / "app.py", root / "README.md", root / "Flipkart_CSAT_Prediction.ipynb"]:
    text = f.read_text(encoding="utf-8")
    if PLACEHOLDER in text:
        f.write_text(text.replace(PLACEHOLDER, sys.argv[1]), encoding="utf-8"); changed += 1
        print("updated", f.name)
print("done" if changed else "placeholder not found (already set?)")
