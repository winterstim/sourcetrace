"""Domain exceptions for invalid extraction input."""


class ExtractInputError(ValueError):
    """A document, path, or request was rejected as invalid input."""


class DocumentPathError(ExtractInputError):
    """A document path is malformed or escapes the allowed roots."""


class DocumentIntegrityError(ExtractInputError):
    """Document content does not match its recorded identity."""


class ExtractionBudgetError(ExtractInputError):
    """A document or doc type exceeds an extraction size budget."""


class SerializationError(ExtractInputError):
    """A value cannot be serialized for storage."""
