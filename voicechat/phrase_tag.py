"""What one request handed to the avatar worker, counted apart from everyone else's. No heavy imports."""
from __future__ import annotations


class PhraseTag:
    """Passed with each phrase a request submits. The worker counts, per tag, the phrases handed in (`submitted`), the ones it has settled
    (`settled`: scheduled, dropped by a barge-in, or failed) and the ones that failed (`failed`). A request then knows about its own
    speech only: not another request's phrase still in wav2vec, and not "nothing pending" when it submitted nothing at all."""

    def __init__(self) -> None:
        self.submitted = 0
        self.settled = 0
        self.failed = 0
        # Where in the audio ring this request's speech ends (set by the worker as it schedules each phrase): how long THIS line plays,
        # whatever a later /speak adds after it. 0 until something has been scheduled.
        self.end_ts = 0.0
        # Set by the request when it gives up waiting: phrases of it that are still queued are dropped, not spoken after the client was told
        # "not scheduled" (a retry would then say the line twice).
        self.cancelled = False
        # Where in the audio ring this request's speech starts (the earliest phrase scheduled), so a request that has to be retracted can cut
        # exactly what it wrote. None until something has been scheduled.
        self.start_ts: float | None = None
        # The session whose clock `start_ts` is on (set with it): a retraction after a session change must not cut the new session's rings.
        self.session_gen: int | None = None

    @property
    def done(self) -> bool:
        """Everything submitted so far has been settled."""
        return self.settled >= self.submitted
