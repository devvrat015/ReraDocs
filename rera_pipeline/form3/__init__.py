"""Form 3 (CA certificate) analyser.

Form 3 is always filed in English, so unlike the certificate families
this package does not have to cope with Marathi OCR. What it does have
to cope with is layout variance between CA firms: the same
regulation-prescribed content is rendered either as one table with
side-by-side Estimated/Incurred columns, or as two separate tables, and
the per-unit sales annexure may be listed flat-by-flat or aggregated to
one row per building.
"""
from .analyser import analyse_form3  # noqa: F401
from .api_schema import serialize_form3_analysis  # noqa: F401
from .schema import Form3Analysis  # noqa: F401
