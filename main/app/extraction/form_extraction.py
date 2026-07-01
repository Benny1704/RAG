from edgar import set_identity, Company
from configuration.config import identity
import posixpath
import json
import os


def extract_form_8k(company_name: str, filed_date: str = None, base_dir: str = None):
    """
        extract form 8-K for the company which is asked, and also have date wise fetch
        params:
            company_name (str): contains company name or company code
            filed_date (str): date which the form as filed
            output_dir (str): where to save the content
        returns:
            8k_object (Company): which contains all attachment details 
    """
    if not identity:
        raise ValueError(
            "Missing IDENTITY. Create main/.env and set IDENTITY=\"Your Name your.email@example.com\" "
            "so SEC EDGAR requests include a valid contact."
        )
    set_identity(identity)

    metadata = {}
    form_8k = Company(company_name).get_filings(form="8-K", filing_date=filed_date)[0]
    if form_8k:
        accession_number = form_8k.accession_number.replace("-", "")
        metadata['cik'] = form_8k.cik
        metadata['company_name'] = form_8k.company
        metadata['file_number'] = form_8k.file_number
        metadata['accession_number'] = accession_number
        metadata['filing_date'] = str(form_8k.filing_date) if form_8k.filing_date else filed_date or ""
        metadata['base_url'] = posixpath.split(form_8k.filing_url)[0] + "/"

        meta_base_path = os.path.join(base_dir, str(form_8k.cik), accession_number)
        os.makedirs(meta_base_path, exist_ok=True)

        metadata_path = os.path.join(meta_base_path, f"{accession_number}_metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=4)
        return form_8k, metadata_path
    return None
