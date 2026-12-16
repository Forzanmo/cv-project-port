"""Write a printable blank answer sheet that project 5's grader understands.

    python scripts/make_bubble_sheet.py            # writes assets/bubble_sheet_blank.png

Print it, fill it in with a dark pen, photograph it flat-ish with all four black
corner squares visible, then grade it with `answer_key`.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2

from cvkit import synth

sheet, _, _, _ = synth.bubble_sheet(0, questions=10, choices=4, answer_key=[0] * 10, photograph=False, blank=True)
os.makedirs("assets", exist_ok=True)
cv2.imwrite("assets/bubble_sheet_blank.png", sheet)
print("wrote assets/bubble_sheet_blank.png (10 questions, choices A-D = 0-3)")
