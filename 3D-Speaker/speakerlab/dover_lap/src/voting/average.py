from typing import Optional, List

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import rankdata

from speakerlab.dover_lap.libs.turn import Turn


class WeightedAverageVoting:
    def __init__(self, gaussian_filter_std: float = 0.01) -> None:
        self.gaussian_filter_std = gaussian_filter_std

    def get_combined_turns(
        self, regions: np.ndarray, start_end: np.ndarray, file_id: str,
        trust_index: Optional[int] = None, trust_min_dur: float = 0.0, stats: Optional[dict] = None,
    ) -> List[Turn]:
        """
        Implements combination using the DOVER-Lap weighted average voting method.

        :param regions, matrix of shape (num_regions, num_speakers, num_hypothesis).
            The value in cell (t, k, n) represents the weight speaker `k` in region `t`
            contributed by hypothesis `n`.
        :param start_end, list of start and end times for each region
        :param trust_index, BETA (not upstream): hypothesis to trust. Works on the MAPPED labels (after label
            mapping, so speaker k means the same person in every hypothesis). Applies ONLY to regions where
            every hypothesis has exactly one speaker AND every hypothesis names a DIFFERENT mapped speaker
            (e.g. 0 / 1 / 2 for three systems); there the output is the trusted hypothesis's speaker. Every
            other region (full or partial agreement such as 0 / 0 / 1, some hypothesis silent, some hypothesis
            overlapping) is decided by the original weighted vote.
        :param trust_min_dur, BETA: only regions at least this long (s) are decided by trust
        :param stats, optional dict filled with trust counters
        """
        raw = regions  # (T, K, N) per-hypothesis weights, before summing / smoothing
        assert (
            regions.shape[0] == start_end.shape[0]
        ), "Regions and start_end must have the same number of rows"

        # Sum the weights from all hypotheses
        regions = np.sum(regions, axis=2)

        # Apply Gaussian filter to the regions matrix along the T axis
        regions = gaussian_filter1d(
            regions, sigma=self.gaussian_filter_std, axis=0, mode="nearest"
        )

        # Get the number of speakers in each region
        num_spks = np.sum(regions, axis=1).round().astype(int)

        # Rank the weights in each region. We use the min method to break ties. This
        # means that if two speakers have the same weight, they will be assigned the
        # rank of the lower speaker. Note that we negate the regions matrix because
        # rankdata() sorts in ascending order.
        spk_ranks_matrix = rankdata(-1 * regions, axis=1, method="min")

        # BETA trust mode: region -> trusted speaker (regions not in the dict use the original rank rule).
        # `raw` holds MAPPED speaker labels, so a disagreement here is a real disagreement after mapping.
        trusted = {}
        if trust_index is not None:
            eps = 1e-6
            active = raw > eps                                   # (T, K, N): mapped speaker k named by hyp n
            single = (active.sum(axis=1) == 1).all(axis=1)       # every hypothesis has exactly one speaker
            # ... and ALL hypotheses name DIFFERENT mapped speakers (N hyps -> N distinct speakers).
            # A partial disagreement (e.g. 2 vs 1) is left to the original vote.
            differ = active.any(axis=2).sum(axis=1) == raw.shape[2]
            n_trust = n_short = 0
            dur_trust = 0.0
            for i in np.nonzero(single & differ)[0]:
                dur = float(start_end[i, 1] - start_end[i, 0])
                if dur < trust_min_dur:
                    n_short += 1
                    continue
                trusted[i] = int(np.nonzero(active[i, :, trust_index])[0][0])
                n_trust += 1; dur_trust += dur
            if stats is not None:
                stats.update(trust_regions=n_trust, trust_dur=dur_trust, short_regions=n_short,
                             vote_regions=len(start_end) - n_trust)

        # Create turns list by combining the regions and start_end
        combined_turns_list = []
        for i in range(len(spk_ranks_matrix)):
            start_time, end_time = start_end[i]
            spk_ranks = spk_ranks_matrix[i]
            if i in trusted:
                combined_turns_list.append(
                    Turn(onset=start_time, offset=end_time, speaker_id=trusted[i], file_id=file_id))
                continue
            for j, spk_rank in enumerate(spk_ranks):
                if spk_rank <= num_spks[i]:
                    turn = Turn(
                        onset=start_time,
                        offset=end_time,
                        speaker_id=j,
                        file_id=file_id,
                    )
                    combined_turns_list.append(turn)

        return combined_turns_list
