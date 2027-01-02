import re

_THREAD_DIRECTIVE_PATTERN = re.compile(
    r"^\s*\.(reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?"
    r"(?:\s*,\s*(\d+))?\s*$",
    re.MULTILINE,
)


def validate_thread_dimensions(ptx, thread_dimensions):
    directive = _THREAD_DIRECTIVE_PATTERN.search(ptx)
    if directive is None:
        return

    directive_name, threads_x, threads_y, threads_z = directive.groups()
    directive_dimensions = (
        int(threads_x),
        int(threads_y) if threads_y is not None else 1,
        int(threads_z) if threads_z is not None else 1,
    )
    if directive_name == "reqntid" and thread_dimensions != directive_dimensions:
        raise ValueError(
            "Candidate payload launch dimensions "
            f"{thread_dimensions} do not match PTX .reqntid "
            f"{directive_dimensions}."
        )
    if directive_name == "maxntid" and any(
        actual > maximum
        for actual, maximum in zip(thread_dimensions, directive_dimensions)
    ):
        raise ValueError(
            "Candidate payload launch dimensions "
            f"{thread_dimensions} exceed PTX .maxntid "
            f"{directive_dimensions}."
        )
