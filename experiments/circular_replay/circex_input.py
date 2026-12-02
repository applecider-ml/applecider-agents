"""Generate the deterministic baseline inputs using skyportal/Circex 81283a9."""
import json
import sys
from pathlib import Path

from circex.extract.regex.extractor import RegexExtractor
from circex.extract.protocol import Circular

if __name__ == "__main__":
    extractor = RegexExtractor()
    records = json.loads(Path(sys.argv[1]).read_text())
    extractions = {str(c["circularId"]): extractor.extract(Circular.from_record(c)).model_dump(mode="json") for c in records}
    Path(sys.argv[2]).write_text(json.dumps(extractions))
