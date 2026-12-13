class SetupError(RuntimeError):
    """A setup step cannot continue; the message says what to do."""


class InsufficientSpaceError(SetupError):
    """The disk cannot hold what still has to be downloaded or unzipped."""


class IncompleteDownloadError(SetupError):
    """A download finished but its files are missing or the wrong size."""


class MissingInputError(SetupError):
    """A step needs the output of an earlier step that has not run."""
