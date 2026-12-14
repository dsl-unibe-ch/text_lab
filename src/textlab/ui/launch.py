r"""Start Text Lab's user interface, the web UI.

A session's launch script (``template/script.sh.erb``) runs, inside the
image::

    python -u -m textlab.ui.launch --port PORT \\
        --base-path /node/HOST/PORT/ --public-host PORTAL --log-dir JOB_FOLDER

The web UI (:mod:`textlab.ui.web`) is served by uvicorn and writes its output
to ``textlab.log`` in the job folder. The launcher's own messages before
that, such as an error about ``TEXT_LAB_UI``, go to Open OnDemand's
``output.log``.

``TEXT_LAB_UI`` chose between the web UI and the Streamlit app until the
Streamlit app was removed. Open OnDemand files deployed before then still
read it, so the site configuration keeps ``TEXT_LAB_UI=web`` until they are
redeployed. The launcher accepts ``web`` or nothing and refuses any other
value, so a configuration that still asks for Streamlit fails visibly
instead of starting something else.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

#: The only value ``TEXT_LAB_UI`` may have, besides being unset or empty.
WEB = "web"

#: Largest upload, in megabytes.
UPLOAD_LIMIT_MB = 10_000

#: The web UI's log file, in the folder given with ``--log-dir``.
LOG_FILE = "textlab.log"


class LaunchError(RuntimeError):
    """The configuration asks for an interface that does not exist."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv: The arguments after the program name; defaults to
            ``sys.argv[1:]``.

    Returns:
        The options: ``port``, ``base_path``, ``public_host`` and
        ``log_dir`` (``None`` when not given).
    """
    parser = argparse.ArgumentParser(
        prog="python -m textlab.ui.launch",
        description="Start the Text Lab web UI.",
    )
    parser.add_argument(
        "--port",
        type=int,
        required=True,
        help="port to listen on, on every address of the node",
    )
    parser.add_argument(
        "--base-path",
        default="",
        help="path the proxy serves the app under, e.g. /node/HOST/PORT/",
    )
    parser.add_argument(
        "--public-host",
        default="",
        help="host name of the Open OnDemand portal, as browsers see it",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        help="folder for the web UI's log; without it, output stays here",
    )
    return parser.parse_args(argv)


def check_interface(environ: Mapping[str, str] | None = None) -> None:
    """Make sure ``TEXT_LAB_UI`` asks for the web UI, if for anything.

    Args:
        environ: Mapping to read from; defaults to ``os.environ``.

    Raises:
        LaunchError: If the variable names anything but ``web``. Case and
            surrounding spaces are ignored.
    """
    environ = os.environ if environ is None else environ
    value = environ.get("TEXT_LAB_UI", "").strip().lower()
    if value in ("", WEB):
        return
    raise LaunchError(
        f"TEXT_LAB_UI={value!r}: Text Lab has only the web UI now (the "
        "Streamlit app was removed). Set TEXT_LAB_UI=web in the site "
        "configuration, or remove it once the Open OnDemand files no "
        "longer read it."
    )


def redirect_output(log_file: Path) -> None:
    """Send this process's standard output and error to ``log_file``.

    The file descriptors themselves are redirected, so the output of
    libraries that write to them directly lands in the log too.

    Args:
        log_file: The log; created readable by the owner only, or appended
            to if it exists.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    descriptor = os.open(
        log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
    )
    os.dup2(descriptor, sys.stdout.fileno())
    os.dup2(descriptor, sys.stderr.fileno())
    os.close(descriptor)


def main(argv: Sequence[str] | None = None) -> int:
    """Start the web UI and return when it stops.

    Args:
        argv: The command-line arguments; see :func:`parse_args`.

    Returns:
        The exit status: 0 after the web UI stopped, 2 on a configuration
        error.
    """
    args = parse_args(argv)
    try:
        check_interface()
    except LaunchError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    log_file = args.log_dir / LOG_FILE if args.log_dir else None
    where = f"; log: {log_file}" if log_file else ""
    print(f"Starting the web UI on port {args.port}{where}")
    if log_file is not None:
        redirect_output(log_file)

    # Imported here, after the output is redirected, so that messages from
    # loading the app land in the log.
    from textlab.ui.web.server import serve

    serve(
        port=args.port,
        base_path=args.base_path,
        public_host=args.public_host,
        upload_limit=UPLOAD_LIMIT_MB * 1000 * 1000,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
