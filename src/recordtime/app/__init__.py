"""Backend for the RecordTime app: a local server the desktop UI talks to.

The UI (``app/`` in the repository, a SwiftUI Mac app) starts ``recordtime serve`` and reads
the follower's position as a stream of :mod:`~recordtime.app.protocol` messages.
"""
