"""
Group identity. Every table, plot, console output and dashboard screen must show this line (project rule).
"""
from .oel_instance import stamp

MEMBERS = [
    ("Muhammad Ahmad", "0000479502"),
    ("Kamran Iqbal", "0000486690"),
    ("Muhammad Sohail Hafeez", "0000486687"),
    ("Muhammad Ali", "0000455268"),
]
CMS_IDS = [cms for _, cms in MEMBERS]
STAMP = stamp(MEMBERS)          # "Name (CMS) | Name (CMS) | ..."
