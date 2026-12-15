"""Host-side match recording and report aggregation."""

from messi.analysis.recording import (
    InMemoryMatchStore,
    MatchRecording,
    MatchRecordingBatch,
    MatchRecordingChunk,
    MatchReportAccumulator,
    make_match_recording_chunk,
    record_match,
    record_match_batch,
)
from messi.analysis.flow_recording import make_policy_recording_chunk, make_policy_summary_chunk
from messi.analysis.report import MatchReport, build_match_report, write_match_report
from messi.analysis.summary import (
    MatchSummaryBatch,
    MatchSummaryChunk,
    make_match_summary_chunk,
    summarize_match_batch,
)

__all__ = [
    "InMemoryMatchStore",
    "MatchRecording",
    "MatchRecordingBatch",
    "MatchRecordingChunk",
    "MatchReport",
    "MatchReportAccumulator",
    "MatchSummaryBatch",
    "MatchSummaryChunk",
    "build_match_report",
    "make_match_recording_chunk",
    "make_match_summary_chunk",
    "make_policy_recording_chunk",
    "make_policy_summary_chunk",
    "record_match",
    "record_match_batch",
    "summarize_match_batch",
    "write_match_report",
]
