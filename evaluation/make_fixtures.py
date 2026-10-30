"""Create evaluation/fixtures/manual.pdf: a small SYNTHETIC product manual.

The content is invented for testing multi-document retrieval. It has a different
topic from sample.pdf, plus overlapping concepts (warranty, errors, maintenance).
"""

from pathlib import Path

import pymupdf

PAGES = [
    "AcmeBot X1 User Manual - Overview and Safety\n\n"
    "The AcmeBot X1 is a robot vacuum cleaner for hard floors and low-pile carpet. "
    "Do not use the robot on wet surfaces or in bathrooms. Keep the charging dock away "
    "from water and heat. Remove cables and small objects from the floor before cleaning.",
    "Battery and Charging\n\n"
    "The AcmeBot X1 uses a 2600 mAh lithium-ion battery. A full charge takes 3 hours and "
    "gives up to 90 minutes of cleaning. When the battery is low the robot returns to its "
    "dock automatically. Store the robot at room temperature if you will not use it for a "
    "long period.",
    "Maintenance\n\n"
    "Empty the dustbin after every cleaning cycle. Replace the HEPA filter every 2 months. "
    "Clean the side brush monthly. The main brush should be replaced every 6 months. "
    "Wipe the cliff sensors with a dry cloth once a month.",
    "Troubleshooting and Warranty\n\n"
    "Error E01 means a wheel is stuck. Error E04 means the main brush is blocked; remove the "
    "brush and clear any hair. Error E07 means the dustbin is missing. The robot connects only "
    "to 2.4 GHz Wi-Fi networks. Warranty: the AcmeBot X1 has a 24-month limited warranty "
    "covering manufacturing defects. The battery is covered for 12 months.",
]

if __name__ == "__main__":
    out = Path(__file__).parent / "fixtures" / "manual.pdf"
    out.parent.mkdir(exist_ok=True)
    doc = pymupdf.open()
    for text in PAGES:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    doc.save(out)
    print(f"wrote {out} ({len(PAGES)} pages)")
