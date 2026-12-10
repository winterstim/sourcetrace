import importlib
import pkgutil
from pathlib import Path

from extract.doc_types.base import (
    DOC_TYPE_REGISTRY,
    CandidateConverter,
    DocTypeSpec,
    FieldSpec,
    UnknownDocTypeError,
    default_output_to_candidates,
    get_doc_type,
    list_doc_types,
    load_prompt_file,
    register_doc_type,
)


def _discover_doc_types() -> None:
    # Only import modules located in this installed package, never arbitrary search paths.
    package_dir = Path(__file__).resolve().parent
    for module_info in sorted(pkgutil.iter_modules([str(package_dir)]), key=lambda m: m.name):
        if module_info.ispkg or module_info.name.startswith("_") or module_info.name == "base":
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        for name, value in vars(module).items():
            if isinstance(value, DocTypeSpec) and name.endswith("_DOC_TYPE"):
                register_doc_type(value)
                globals()[name] = value


_discover_doc_types()

__all__ = [
    "DOC_TYPE_REGISTRY",
    "SEC_FILING_DOC_TYPE",
    "SYNTHETIC_INVOICE_DOC_TYPE",
    "CandidateConverter",
    "DocTypeSpec",
    "FieldSpec",
    "UnknownDocTypeError",
    "default_output_to_candidates",
    "get_doc_type",
    "list_doc_types",
    "load_prompt_file",
    "register_doc_type",
]
