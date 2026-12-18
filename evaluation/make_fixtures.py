"""Create the small SYNTHETIC PDFs in evaluation/fixtures. All people, companies and facts are invented.

- manual.pdf: a product manual for testing multi-document retrieval. It has a different topic from
  sample.pdf, plus overlapping concepts (warranty, errors, maintenance).
- letter.pdf: an everyday two-page letter. Letters rarely call themselves "document" or "summary", and the
  important parts (deadline, who to contact) are at the end.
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

LETTER = [
    "Harbour View Homes\n14 Quay Street, Northport\n\nMs Jordan Ellis\nFlat 7, 22 Mill Lane, Northport\n\n"
    "3 March 2026\nOur reference: HV-20417\n\nDear Ms Ellis,\n\n"
    "We are writing to tell you about two changes that affect your home: a new monthly rent, and repair works to the "
    "windows and roof of your building.\n\n"
    "Your rent is currently 640 pounds a month. From 1 May 2026 it will be 672 pounds a month, an increase of 5 percent. "
    "We review rents once a year. This year our costs for insurance and building maintenance went up by more than 8 percent, "
    "and we have kept the increase below that. If you pay by standing order, please ask your bank to change the amount before "
    "the first payment in May. If you pay by direct debit, we will change it for you and you do not need to do anything.\n\n"
    "If the new rent would be hard for you to afford, please talk to us early. Our support team can check whether you can get "
    "help with housing costs, and can agree a payment plan with you. Asking for help will not affect your tenancy.",
    "The repair works start on 18 May 2026 and should take about six weeks. Scaffolding will go up around the building in the "
    "week before. Workers will be on site from 8 am to 5 pm, Monday to Friday, and there will be some noise.\n\n"
    "We need to come into your flat on one day to replace the bedroom and kitchen windows. Our contractor, Brightline "
    "Roofing and Glazing, will write to you with a date at least ten days before. Someone over 18 must be at home. Please move "
    "furniture one metre away from the windows and take down any curtains or blinds.\n\n"
    "You have the right to object to the new rent. To do this, write to us or apply to the housing tribunal before "
    "14 April 2026. If we do not hear from you by then, the new rent will start as planned.\n\n"
    "If you have questions, call Priya Raman, your housing officer, on 01632 960417, or email homes@harbourview.example.\n\n"
    "Yours sincerely,\nTomasz Wren\nHead of Tenancy Services",
]


def write(name: str, pages: list[str]) -> None:
    out = Path(__file__).parent / "fixtures" / name
    out.parent.mkdir(exist_ok=True)
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=11)
    doc.save(out)
    print(f"wrote {out} ({len(pages)} pages)")


if __name__ == "__main__":
    write("manual.pdf", PAGES)
    write("letter.pdf", LETTER)
