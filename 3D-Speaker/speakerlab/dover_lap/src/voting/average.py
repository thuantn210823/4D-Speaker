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
        :param trust_index, BETA (not upstream): hypothesis to trust. In a region where the vote gives ONE
            speaker but the hypotheses name different (mapped) speakers, the trusted hypothesis decides who:
            its speaker if it has one there, the best-voted of its speakers if it has several, the normal
            vote if it is silent there. The number of speakers (overlap or not) is still decided by the vote.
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

        # BETA trust mode: chosen speakers per region (None = original rank rule)
        trusted = {}
        if trust_index is not None:
            eps = 1e-6
            n_trust = n_vote = 0
            dur_trust = dur_vote = 0.0
            for i in range(len(spk_ranks_matrix)):
                if num_spks[i] != 1:
                    continue
                named = np.nonzero(raw[i].sum(axis=1) > eps)[0]  # speakers named by any hypothesis
                dur = float(start_end[i, 1] - start_end[i, 0])
                if len(named) < 2 or dur < trust_min_dur:
                    continue  # all systems agree (or region too short): plain vote
                mine = np.nonzero(raw[i, :, trust_index] > eps)[0]
                if len(mine) == 0:
                    n_vote += 1; dur_vote += dur  # trusted system silent here -> vote
                    continue
                trusted[i] = int(mine[np.argmax(regions[i, mine])]) if len(mine) > 1 else int(mine[0])
                n_trust += 1; dur_trust += dur
            if stats is not None:
                stats.update(trust_regions=n_trust, trust_dur=dur_trust, vote_regions=n_vote, vote_dur=dur_vote)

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
