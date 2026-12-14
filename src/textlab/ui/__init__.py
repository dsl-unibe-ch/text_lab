"""User interfaces for Text Lab.

Each interface lives in its own subpackage and calls the backend in
``textlab.features`` and ``textlab.common``; the backend never calls back into
this package. Today there is one interface, the web UI in
``textlab.ui.web``, started by :mod:`textlab.ui.launch`.
"""
