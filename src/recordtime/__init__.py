"""RecordTime: real-time score following for piano.

Score positions are measured in quarter notes from the start of the score ("quarters"),
tempo in quarters per minute (QPM) and time in seconds.
"""

from recordtime.score import Score, ScoreEvent, load_score

__all__ = ["Score", "ScoreEvent", "load_score"]
__version__ = "0.1.0"
