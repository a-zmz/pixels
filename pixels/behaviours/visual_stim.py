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
                            get_stim_labels)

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
        events_arr = np.zeros(N, dtype=np.uint64)

        ''' >>> stamp events >>> '''
        # pre and post stim dark
        in_dark = np.array(
            [StimulusType.from_str(stat).in_dark for stat in data.stim_type]
        )

        # treat darks as trials too
        self._stamp_edges(
            array=events_arr,
            state=in_dark,
            on_flag=np.uint64(Events.trial_start),
            off_flag=np.uint64(Events.trial_end),
        )

        dark_diff = np.diff(
            np.asarray(in_dark, dtype=np.int8),
            prepend=0,
            append=0,
        )
        # stamp session start when pre dark starts
        np.bitwise_or.at(
            events_arr,
            np.flatnonzero(dark_diff == 1)[0],
            np.uint64(Events.session_start),
        )
        # stamp session end when post dark ends
        np.bitwise_or.at(
            events_arr,
            (np.flatnonzero(dark_diff == -1) - 1)[-1],
            np.uint64(Events.session_end),
        )

        # check screen status
        is_uniform = np.array(
            [ScreenStatus.from_str(stat).uniform for stat in data.status]
        )
        is_gray = (data.status == "grey").values & ~in_dark
        is_black = (data.status == "black").values & ~in_dark
        is_static = np.array(
            [ScreenStatus.from_str(stat).static for stat in data.status]
        )
        is_drifting = np.array(
            [ScreenStatus.from_str(stat).drifting for stat in data.status]
        )
        is_movie = np.array(
            [ScreenStatus.from_str(stat) == ScreenStatus.MOVIE
             for stat in data.status]
        )

        for (state, on_flag, off_flag) in (
            (in_dark, Events.dark_on, Events.dark_off),
            (is_static, Events.static_on, Events.static_off),
            (is_drifting, Events.drift_on, Events.drift_off),
            (is_gray, Events.gray_on, Events.gray_off),
            (is_black, Events.black_on, Events.black_off),
        ):
            self._stamp_edges(
                array=events_arr,
                state=state,
                on_flag=np.uint64(on_flag),
                off_flag=np.uint64(off_flag),
            )

        # stamp trial ends
        end_bool = np.zeros(N, dtype=bool)
        gaps = np.where(data.index.diff() > 1)[0] - 1
        # add last end
        gaps = np.append(gaps, data.index.get_indexer([data.index[-1]]))
        end_bool[gaps] = True
        # end of stims, not in dark
        stim_end = end_bool & ~in_dark

        assert np.all(data.iloc[stim_end, :].status == "end")
        # check number of trials
        assert (
            data.iloc[stim_end, :].shape[0]
            == data[~in_dark].trial_id.nunique()
        )
        # stim ends at last frame, right before the end row
        ends = gaps.copy()
        ends[1:-1] = data.index.get_indexer(data.iloc[stim_end, :].index) - 1
        np.bitwise_or.at(events_arr, ends, np.uint64(Events.trial_end))

        # add first start
        starts = np.insert(gaps[:-1]+1, 0, 0)
        # double check if screen at start of trial is static or uniform
        assert np.all(is_uniform[starts] | is_static[starts])

        # stamp trial starts
        start_bool = np.zeros(N, dtype=bool)
        start_bool[starts] = True
        # start of stims, not in dark
        trial_start = start_bool & ~in_dark

        # check number of trials
        assert (
            data.iloc[trial_start, :].shape[0]
            == data[~in_dark].trial_id.nunique()
        )
        np.bitwise_or.at(
            events_arr,
            np.where(trial_start)[0],
            np.uint64(Events.trial_start),
        )
        ''' <<< stamp events <<< '''

        ''' >>> stamp stim params >>> '''
        groups = data.groupby("stim_type")
        for stim_type, group in groups:
            # do not stamp end row to avoid confusion in retinotopy
            if "movie" in stim_type:
                # movie trials have two rows of end in status, we drop the last
                # one
                dropped = group.query("event != 'E'")
            else:
                dropped = group.query("status != 'end'")

            # get labels
            labels = get_stim_labels(dropped, StimulusType.from_str(stim_type))
            # get index
            group_idx = data.index.get_indexer(dropped.index)
            # stamp
            stim_type_arr[group_idx] = labels
        ''' <<< stamp stim params <<< '''

        # return typed arrays
        return LabeledEvents(
            timestamps = data.index.values,
            stim_type = stim_type_arr,
            events = events_arr,
        )
