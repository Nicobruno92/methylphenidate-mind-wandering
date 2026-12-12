class BehNotFound(Exception):
    def __init__(self, message="Beheavioral data not found"):
        self.message = message
        super().__init__(self.message)

class InconsistentAnnotationsWithBeh(Exception):
    def __init__(self, message="Annotations are inconsistent with behavioral data"):
        self.message = message
        super().__init__(self.message)

class StimChannelNotFound(Exception):
    def __init__(self, message="Stim channel not found"):
        self.message = message
        super().__init__(self.message)

class PartialAnnotationMatch(Exception):
    """Raised when annotations partially match behavioral data (usable but incomplete)."""
    def __init__(self, message="Partial annotation match", n_matched=0, n_expected=0):
        self.message = message
        self.n_matched = n_matched
        self.n_expected = n_expected
        super().__init__(self.message)