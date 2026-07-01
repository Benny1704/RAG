from edgar.entity.filings import EntityFiling
from configuration.config import doc_to_skip
import os


def extract_all_attachments(form_8k: EntityFiling, output_dir: str):
    """
        extract the attachments from the form 8k all .htm or .html files
        params:
            form_8k (EntityFiling): contains form details and attachments
            output_dir (str): where to save all the documents
        returns:
            (str): response about the process.
    """
    attachments = form_8k.attachments
    try:
        for attachment in attachments:
            if attachment.document.lower().endswith(tuple(doc_to_skip)):
                print("attachment founded:", attachment.document, ", description:", attachment.description)
                accession_number = form_8k.accession_number.replace("-", "")
                save_path = os.path.join(output_dir, str(form_8k.cik), accession_number)
                attachment.download(path=save_path)
        return accession_number
    except Exception as err:
        return f"Downloading attachments failed due to, {err}"
