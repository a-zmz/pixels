"""
This module provides visual stim task specific operations.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from pixels import PixelsError
from pixels.behaviours import Behaviour
from pixels.configs import *

from visual_stim.base import (Stim, ScreenStatus, StimulusType, Events,
                            stim_labels)

class LabeledEvents(NamedTuple):
    """Return type: timestamps + int fields for stim_type, outcome & events."""
    timestamps: np.ndarray # shape (N,)
    stim_type: np.ndarray # shape (N,) dtype int64
    events: np.ndarray # shape (N,) dtype uint64


class VisualStim(Behaviour):
    @staticmethod
    def _stamp_edges(array, state, on_flag, off_flag):
        """
        Stamp on_flag at the first and off_flag at the last sample of every True run.
        """
        d = np.diff(np.asarray(state, dtype=np.int8), prepend=0, append=0)
        # rises, first 1
        np.bitwise_or.at(array, np.flatnonzero(d == 1), on_flag)
        # falls, last 1
        np.bitwise_or.at(array, np.flatnonzero(d == -1) - 1, off_flag)

    def _extract_action_labels(self, session, data) -> LabeledEvents:
        """
        Go over every frame in data and assign:
         - `events_arr[i]` := bitmask of Events that occur at frame i
         - `outcomes_arr[i]` := the trial‐outcome (one and only one TrialType)
           at i
        """
        N = len(data)
        stim_type_arr = np.zeros(N, dtype=np.int64)
        outcomes_arr = np.zeros(N, dtype=np.int64)
        events_arr = np.zeros(N, dtype=np.uint64)


        # return typed arrays
        return LabeledEvents(
            timestamps = data.index.values,
            stim_type = stim_type,
            outcome = outcomes_arr,
            events = events_arr,
        )
